import torch
import torch.nn as nn
import math
from pathlib import Path
from tokenizers import Tokenizer
from decision_dnc import DNC  
from datetime import datetime
import pdb

device = "cuda" if torch.cuda.is_available() else "mps" if torch.has_mps or torch.backends.mps.is_available() else "cpu"

def log_memory_summary(step, phase, stage):
    if torch.cuda.is_available():
        summary = torch.cuda.memory_summary()
        print(f"Memory Summary at Step {step} - {phase} {stage}:\n{summary}\n")


def get_dnc(config, seq_len, d_model,device,DNC_hidden_size, tgt_tokenizer):
    """
    Initialize the Differentiable Neural Computer (DNC) model.

    Args:
    - config (dict): Configuration dictionary containing DNC parameters.
    - seq_len (int): Sequence length of the transformer output.
    - d_model (int): Dimension of the model from the transformer output.

    Returns:
    - dnc (DNC): Initialized DNC model.
    """
    # Calculate input and output sizes based on the transformer output dimensions
    input_size = seq_len  * d_model #+ int(DNC_hidden_size / 3) # Input size for DNC
    output_size = seq_len  * d_model #+ int(DNC_hidden_size / 3) # Input size for DNC

    print("input size", input_size)


    # Controller configuration for DNC
    controller_config = {
        'hidden_size': config['DNC_hidden_size'],
        'num_layers': config['DNC_num_layers']
    }

    # Memory configuration for DNC
    memory_config = {
        'memory_size': config['DNC_memory_size'],
        'word_size': config['DNC_word_size'],
        'num_reads': config['DNC_num_reads'],
        'num_writes': config['DNC_num_writes']
    }

    # Initialize the DNC
    dnc = DNC(
        input_size=input_size,
        output_size=output_size,
        controller_config=controller_config,
        memory_config=memory_config,
        device = device,
        #tgt_tokenizer = tgt_tokenizer,
        Controller=nn.LSTM  # or any other controller
    ).to(device)

    return dnc

class DNCWrapper(nn.Module):
    def __init__(self, dnc):
        super().__init__()
        self.dnc = dnc

    def forward(self, x):
        # Pass the input through the DNC
        dnc_output = self.dnc(x)
        # Reshape based on input dimensions
        batch_size, seq_len, d_model = x.shape
        dnc_output = dnc_output.view(batch_size, seq_len, d_model)
        return dnc_output


class LayerNormalization(nn.Module):
    def __init__(self, features: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        #tuning variables, learned by model, to ampliy values if 0-1 too restrtictive
        #nn.parameter makes it learnable
        self.alpha = nn.Parameter(torch.ones(features)) # alpha is a learnable parameter
        self.bias = nn.Parameter(torch.zeros(features)) # bias is a learnable parameter

    def forward(self, x):
        # x: (batch, seq_len, hidden_size)
         # Keep the dimension for broadcasting
        mean = x.mean(dim = -1, keepdim = True) # (batch, seq_len, 1)
        # Keep the dimension for broadcasting
        std = x.std(dim = -1, keepdim = True) # (batch, seq_len, 1)
        # eps is to prevent dividing by zero or when std is very small
        return self.alpha * (x - mean) / (std + self.eps) + self.bias

#feedforward has jsut two layers, 512 to 2048 and 2048 to 512
class FeedForwardBlock(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        #bias is true by default
        self.linear_1 = nn.Linear(d_model, d_ff) # w1 and b1
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model) # w2 and b2

    def forward(self, x):
        #input tensot -> matrix 1 to new tensor -> matrix 2 to output, droput in between
        # (batch, seq_len, d_model) --> (batch, seq_len, d_ff) --> (batch, seq_len, d_model)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))
    
class InputEmbeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        # (batch, seq_len) --> (batch, seq_len, d_model)
        # Multiply by sqrt(d_model) to scale the embeddings according to the paper
        return self.embedding(x) * math.sqrt(self.d_model)
    

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        # Create a matrix of shape (seq_len, d_model)
        pe = torch.zeros(seq_len, d_model)
        # Create a vector of shape (seq_len)
        #word inside sentence
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1) # (seq_len, 1)
        # Create a vector of shape (d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)) # (d_model / 2)
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term) # sin(position * (10000 ** (2i / d_model))
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term) # cos(position * (10000 ** (2i / d_model))
        # Add a batch dimension to the positional encoding
        pe = pe.unsqueeze(0) # (1, seq_len, d_model)
        # Register the positional encoding as a buffer
        #buffer saves state of model
        self.register_buffer('pe', pe)

    def forward(self, x):
        #requires_grad false: vector is not learned, fixed
        #x = x + self.pe[:, :x.size(1), :].requires_grad_(False) # (batch, seq_len, d_model)
        x = x + self.pe[:, :x.shape[1], :].requires_grad_(False) # (batch, seq_len, d_model)
        return self.dropout(x)

class ResidualConnection(nn.Module):
    
        def __init__(self, features: int, dropout: float) -> None:
            super().__init__()
            self.dropout = nn.Dropout(dropout)
            #we need norm because normlaisation happens in the other layer,
            #which is skipped here
            self.norm = LayerNormalization(features)
    
        def forward(self, x, sublayer):
            #in pper, order of norm and subalyer was reverse here
            return x + self.dropout(sublayer(self.norm(x)))


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float) -> None:
        super().__init__()
        self.d_model = d_model # Embedding vector size
        self.h = h # Number of heads
        # Make sure d_model is divisible by h
        assert d_model % h == 0, "d_model is not divisible by h"

        self.d_k = d_model // h # Dimension of vector seen by each head
        self.w_q = nn.Linear(d_model, d_model, bias=False) # Wq
        self.w_k = nn.Linear(d_model, d_model, bias=False) # Wk
        self.w_v = nn.Linear(d_model, d_model, bias=False) # Wv
        self.w_o = nn.Linear(d_model, d_model, bias=False) # Wo hX d_v,d_model (d_v = d_k)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    #callable from otuside without needing isntance of class
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]
        # Just apply the formula from the paper
        # (batch, h, seq_len, d_k) --> (batch, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            # Write a very low value (indicating -inf) to the positions where mask == 0
            attention_scores.masked_fill_(mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim=-1) # (batch, h, seq_len, seq_len) # Apply softmax
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        # (batch, h, seq_len, seq_len) --> (batch, h, seq_len, d_k)
        # return attention scores which can be used for visualization
        return (attention_scores @ value), attention_scores
    
    def forward(self, q, k, v, mask):
        query = self.w_q(q) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        key = self.w_k(k) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        value = self.w_v(v) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)

        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

        # Calculate attention
        x, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)
        #print("attention_scores",self.attention_scores.shape)

        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        # Multiply by Wo
        # (batch, seq_len, d_model) --> (batch, seq_len, d_model)  
        return self.w_o(x)
    

class EncoderBlock(nn.Module):
    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, feed_forward_block: FeedForwardBlock, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(2)])

    #src_mask: applied to input of encoder, fpr padding words
    #we don't want them itneractign with other words
    def forward(self, x, src_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x
    
class Encoder(nn.Module):
    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class DecoderBlock(nn.Module):
    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, cross_attention_block: MultiHeadAttentionBlock, feed_forward_block: FeedForwardBlock, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(features, dropout) for _ in range(3)])

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connections[2](x, self.feed_forward_block)
        return x

class DNCDecoderBlock(nn.Module):
    """
    A special decoder block using a DNC in place of the feedforward block.
    """
    def __init__(self, features: int, self_attention_block: MultiHeadAttentionBlock, cross_attention_block: MultiHeadAttentionBlock, dnc: DNC, dropout: float) -> None:
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.dnc = dnc  # Replace feedforward with DNC
        #Importnat! if not wrapped her,e it doesn't regsiter as part of the model!
        self.dnc_wrapper = DNCWrapper(dnc)  # Wrap the DNC here
        self.residual_connections = nn.ModuleList([
            ResidualConnection(features, dropout),  # Self-attention
            ResidualConnection(features, dropout),  # Cross-attention
            ResidualConnection(features, dropout)   # DNC
        ])

    # src_mask from encoder, for input
    # tgt_mask, target mask, from decoder, for target
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connections[2](x, self.dnc_wrapper)
        return x
    


class EnhancedDecoder(nn.Module):
    """
    Decoder with standard blocks and a final DNC decoder block.
    """
    def __init__(self, features: int, layers: nn.ModuleList, dnc_decoder_block: DNCDecoderBlock) -> None:
        super().__init__()
        self.layers = layers
        self.dnc_decoder_block = dnc_decoder_block
        self.norm = LayerNormalization(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        # Apply the DNC decoder block at the end
        x = self.dnc_decoder_block(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)



class Decoder(nn.Module):
    def __init__(self, features: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)
    
#lineaer layer after decoder
#"projects" the embeddings back to the vocabulary
#so 512 to 30.000?
class ProjectionLayer(nn.Module):

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x) -> None:
        # (batch, seq_len, d_model) --> (batch, seq_len, vocab_size)
        #in the video there was softmax already here?
        #reason: https://github.com/hkproj/pytorch-transformer/issues/7
        return self.proj(x)
    
class Transformer(nn.Module):

    #src_embed, tgt_embed_ embeddingas for didferent languages. 
    #I suppsoe Ic an jsut inut the same one if I trian on english?
    #or maybe there is multilangugae embedding?
    def __init__(self, encoder: Encoder, decoder: Decoder, src_embed: InputEmbeddings,
                tgt_embed: InputEmbeddings, src_pos: PositionalEncoding,
                tgt_pos: PositionalEncoding, projection_layer: ProjectionLayer, dnc) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

        self.dnc = dnc

    def get_dnc(self):
        return self.dnc

    #seperate fucntions becuase we don't need to recalcualte encoder each time
    #we also want output for visulaiton 
    def encode(self, src, src_mask):
        # (batch, seq_len, d_model)
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(self, encoder_output: torch.Tensor, src_mask: torch.Tensor, tgt: torch.Tensor, tgt_mask: torch.Tensor):
        # (batch, seq_len, d_model)
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)

    def project(self, x):
        # (batch, seq_len, vocab_size)
        return self.projection_layer(x)

def build_transformer(config):
    src_tokenizer = Tokenizer.from_file(str(Path(config['dataloader_save_path'] + '/tokenizer_src.json')))
    tgt_tokenizer = Tokenizer.from_file(str(Path(config['dataloader_save_path'] + '/tokenizer_tgt.json')))
    src_vocab_size = src_tokenizer.get_vocab_size()
    tgt_vocab_size = tgt_tokenizer.get_vocab_size()
    src_seq_len = config['max_sequence_length']
    tgt_seq_len = config['max_sequence_length']
    seq_len = config['max_sequence_length']
    d_model = config['embedding_size']
    N = config['num_encoder_layers']
    h = config['num_attention_heads']
    dropout = config['dropout_rate']
    d_ff = config['dim_feedforward']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DNC_hidden_size = config['DNC_hidden_size']

    dnc = get_dnc(config, seq_len, d_model, device, DNC_hidden_size, tgt_tokenizer)
    #dnc = get_dnc(config, seq_len, d_model, device)
    # Create the embedding layers
    src_embed = InputEmbeddings(d_model, src_vocab_size)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)
    # Create the positional encoding layers
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)

    # Create the encoder blocks
    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        encoder_block = EncoderBlock(d_model, encoder_self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)

    # Create the decoder blocks
    decoder_blocks = []
    for _ in range(N - 1):  # Leave one slot for the DNC block
        decoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        decoder_cross_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(d_model, decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)

    # Create the DNC decoder block
    dnc_decoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
    dnc_decoder_cross_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
    dnc_decoder_block = DNCDecoderBlock(d_model, dnc_decoder_self_attention_block, dnc_decoder_cross_attention_block, dnc, dropout)

    # Create the encoder and decoder
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = EnhancedDecoder(d_model, nn.ModuleList(decoder_blocks), dnc_decoder_block)

    # Create the projection layer
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    # Create the transformer
    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer,dnc)

    # Initialize the parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer