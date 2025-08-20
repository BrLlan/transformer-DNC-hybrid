import torch
import torch.nn as nn
import math
from pathlib import Path
from tokenizers import Tokenizer
from dnc_with_transformer_controller import DNC  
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
      
    input_size = seq_len  #* d_model #+ int(DNC_hidden_size / 3) # Input size for DNC
    output_size = seq_len  #* d_model #+ int(DNC_hidden_size / 3) # Input size for DNC

    print("input size", input_size)



    # Controller configuration for DNC with Transformer controller
    controller_config = {
        #"d_model": 256,
        "nhead": 2,
        "dim_feedforward": 48,
        "dropout": 0.1,
        "activation": "relu",
        "num_layers": 2  # this is only for DNC class, not TransformerEncoderLayer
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
        d_model = d_model,
        input_size=input_size,
        output_size=output_size,
        controller_config=controller_config,
        memory_config=memory_config,
        device = device,
        tgt_tokenizer = tgt_tokenizer,
        Controller=nn.LSTM  # or any other controller
    )

    return dnc

#for each item we calcualte mean and variance and subteact mean
#and dvidie by absolute variance (sqauroot of square)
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

    #dmodel: output vector size
    #vocab_size: how many words inv ocubalry
    #nn.Embedding: A simple lookup table that stores embeddings of a fixed dictionary and size.
    #This module is often used to store word embeddings and retrieve them using indices. The input to the module is a list of indices, and the output is the corresponding word embeddings.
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
            #print("x shape",x.shape)

            #print("self.dropout(sublayer(self.norm(x))) shape",self.dropout(sublayer(self.norm(x))).shape)
            #return x + self.dropout(sublayer(self.norm(x)))
            sublayer_output = self.dropout(sublayer(self.norm(x)))
            
            # Truncate sublayer_output to match x's sequence length
            sublayer_output_truncated = sublayer_output[:, :x.size(1), :]
            #print(" sublayer_output_truncated.shape2:", sublayer_output_truncated.shape, "version:", sublayer_output_truncated._version)

            #print(" x + sublayer_output_truncated.shape2:", (x + sublayer_output_truncated).shape, "version:", (x + sublayer_output_truncated)._version)

            return x + sublayer_output_truncated


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float, dnc: DNC, config, tokenizer) -> None:
        super().__init__()
        self.d_model = d_model # Embedding vector size
        self.h = h # Number of heads
        # Make sure d_model is divisible by h
        self.dnc = dnc
        assert d_model % h == 0, "d_model is not divisible by h"

        self.d_k = d_model // h # Dimension of vector seen by each head
        self.w_q = nn.Linear(d_model, d_model, bias=False) # Wq
        self.w_k = nn.Linear(d_model, d_model, bias=False) # Wk
        self.w_v = nn.Linear(d_model, d_model, bias=False) # Wv
        self.w_o = nn.Linear(d_model, d_model, bias=False) # Wo hX d_v,d_model (d_v = d_k)
        self.dropout = nn.Dropout(dropout)
        self.config = config
        self.tokenizer = tokenizer

    @staticmethod
    #callable from otuside without needing isntance of class
    def attention(query, key, value, mask, dropout: nn.Dropout):
        d_k = query.shape[-1]
        # Just apply the formula from the paper
        # (batch, h, seq_len, d_k) --> (batch, h, seq_len, seq_len)
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            # Dynamically expand the mask right before applying it to attention_scores

            # Determine expanded sequence length from attention_scores shape
            expanded_seq_len = attention_scores.shape[-1]  # This is seq_len + the length of DNC memory

            # attention_scores shape: [batch_size, h, attention_seq_len_q, attention_seq_len_k]
            batch_size, h, attention_seq_len_q, attention_seq_len_k = attention_scores.shape

            # mask shape: [batch_size, 1, mask_seq_len_q, mask_seq_len_k]
            mask_seq_len_q = mask.shape[-2]
            mask_seq_len_k = mask.shape[-1]

            # Create a new mask of ones with shape matching attention_scores (except for h)
            new_mask = torch.ones(
                batch_size, 1, attention_seq_len_q, attention_seq_len_k, device=mask.device
            )

            # Copy existing mask into the new mask
            new_mask[:, :, :mask_seq_len_q, :mask_seq_len_k] = mask

            # Now use new_mask
            attention_scores.masked_fill_(new_mask == 0, -1e9)
        attention_scores = attention_scores.softmax(dim=-1) # (batch, h, seq_len, seq_len) # Apply softmax
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        return (attention_scores @ value), attention_scores
    
    def forward(self, q, k, v, mask):

        query = self.w_q(q) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        key = self.w_k(k) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        value = self.w_v(v) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)

        h_q, h_k, h_v = self.dnc.get_cell_state_parts()
        h_q = h_q.unsqueeze(1)
        h_k = h_k.unsqueeze(1)
        h_v = h_v.unsqueeze(1)

        # Check batch size and slice h_q, h_k, h_v to match the batch size of query, key, value
        """if h_q.size(0) != query.size(0):
            h_q = h_q[:query.size(0), :, :]
            h_k = h_k[:key.size(0), :, :]
            h_v = h_v[:value.size(0), :, :]"""

        # Concatenate along the sequence length dimension (dimension 1)
        #print("h_q shape", h_q.shape)

        try:
            query = torch.cat((query, h_q), dim=1)  # Shape: [batch_size, seq_len + 1, d_model]
        except Exception:
            print("query shape", query.shape)
            print("key shape", key.shape)
            print("value shape", value.shape)
            print("h_q shape", h_q.shape)
        key = torch.cat((key, h_k), dim=1)      # Shape: [batch_size, seq_len + 1, d_model]
        value = torch.cat((value, h_v), dim=1)  # Shape: [batch_size, seq_len + 1, d_model]

        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)
        #print(" query.shape2:", query.shape, "version:", query._version)

        # Calculate attention
        x, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)
        #x, attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)

        #After computing x (the weighted values for each head), the results are concatenated across the heads:
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

        # Flatten x and send to the DNC
        batch_size, current_seq_len, d_model_dim = x.shape
        #print("x shape",x.shape)

        # Retrieve values from config and tokenizer
        target_seq_len = self.config['max_sequence_length']  # Expected sequence length from config
        padding_token_id = self.tokenizer.token_to_id('[PAD]')  # Get padding token ID from the tokenizer

        # Check the current sequence length
        batch_size, current_seq_len, d_model_dim = x.shape

        # If x is shorter than the target sequence length, pad it along the sequence dimension
        if current_seq_len <= target_seq_len:
            #plus whatever size the dnc cell state has, +1 onyl for testign
            padding_amount = target_seq_len +1 - current_seq_len
            # Create padding tensor with the correct dimensions and fill with padding token ID
            padding_tensor = torch.full((batch_size, padding_amount, d_model_dim), padding_token_id, device=x.device)
            x = torch.cat((x, padding_tensor), dim=1)  # Concatenate padding to the end of each sequence

        return self.w_o(x)


class EncoderBlock(nn.Module):
    #we call it self-attention because in the
    #case of the encoder it is applied to the same input with three different roles
    #the role of query of the key and the value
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
    def __init__(self, features: int, layers: nn.ModuleList, dnc: DNC) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)
        self.dnc = dnc  # Add DNC
    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
            batch_size, current_seq_len, d_model_dim = x.shape
        #print("x shape",x.shape)
        
        x = self.dnc(x)
        #print("x shape after dnc",x.shape)

        return self.norm(x)

#queries coming formd ecoder use keys and vlaues from encoder
#called cross attention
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


class Decoder(nn.Module):
    def __init__(self, features: int, layers: nn.ModuleList, dnc: DNC) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)
        self.dnc = dnc  # Add DNC

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        
        x = self.dnc(x)

        return self.norm(x)
    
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
    def __init__(self, encoder: Encoder, decoder: Decoder, src_embed: InputEmbeddings, tgt_embed: InputEmbeddings, 
                 src_pos: PositionalEncoding, tgt_pos: PositionalEncoding, projection_layer: ProjectionLayer, 
                 config: dict, device: torch.device, dnc) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

        seq_len = config['max_sequence_length']
        d_model = config['embedding_size']
        DNC_hidden_size = config['DNC_hidden_size']
        self.dnc = dnc


    
    def get_dnc(self):
        return self.dnc
    
    def encode(self, src, src_mask):
        # (batch, seq_len, d_model)
        src = self.src_embed(src)
        src = self.src_pos(src)
        #print(src.shape)
        #print(src_mask.shape)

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
    src_tokenizer = Tokenizer.from_file(str(Path(config['dataloader_save_path'] + '/tokenizer_src.json' )))
    tgt_tokenizer = Tokenizer.from_file(str(Path(config['dataloader_save_path'] + '/tokenizer_tgt.json' )))   
    """src_vocab_size = config['vocabulary_size']
    tgt_vocab_size = config['vocabulary_size']"""
    #src_vocab_size = Tokenizer.from_file(str(Path(config['dataloader_save_path'] + '/tokenizer_en.json' ))).get_vocab_size()
    #tgt_vocab_size = Tokenizer.from_file(str(Path(config['dataloader_save_path'] + '/tokenizer_it.json' ))).get_vocab_size()
    src_vocab_size = Tokenizer.from_file(str(Path(config['dataloader_save_path'] + '/tokenizer_src.json' ))).get_vocab_size()
    tgt_vocab_size = Tokenizer.from_file(str(Path(config['dataloader_save_path'] + '/tokenizer_tgt.json' ))).get_vocab_size()
    src_seq_len = config['max_sequence_length']
    tgt_seq_len = config['max_sequence_length']
    seq_len = config['max_sequence_length']
    d_model = config['embedding_size']
    N = config['num_encoder_layers']
    h = config['num_attention_heads']
    dropout = config['dropout_rate']
    d_ff = config['dim_feedforward']
    attention_type = config['attention_type']
    positional_encoding_type = config['positional_encoding_type']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DNC_hidden_size = config['DNC_hidden_size']
    dnc = get_dnc(config, seq_len, d_model, device,DNC_hidden_size,tgt_tokenizer)
    

    # Create the embedding layers
    src_embed = InputEmbeddings(d_model, src_vocab_size)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)
    # Create the positional encoding layers
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)
    # Create the encoder blocks
    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout, dnc, config, tgt_tokenizer)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        encoder_block = EncoderBlock(d_model, encoder_self_attention_block, feed_forward_block, dropout)
        encoder_blocks.append(encoder_block)

    # Create the decoder blocks
    decoder_blocks = []
    for _ in range(N):
        decoder_self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout, dnc, config, tgt_tokenizer)
        decoder_cross_attention_block = MultiHeadAttentionBlock(d_model, h, dropout, dnc, config, tgt_tokenizer)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(d_model, decoder_self_attention_block, decoder_cross_attention_block, feed_forward_block, dropout)
        decoder_blocks.append(decoder_block)
    
    # Create the encoder and decoder
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks),dnc)
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks),dnc)
    
    # Create the projection layer
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    # Create the transformer
    transformer = Transformer(encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer, config, device, dnc)
    


    
    # Initialize the parameters
    #xavier uniform initliases apramters non-randomly to make trianing faster
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer
