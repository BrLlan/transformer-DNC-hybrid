import torch
import torch.nn as nn
import math
from pathlib import Path
from tokenizers import Tokenizer
from memory_dnc import DNC  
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
    #input_size = seq_len * d_model  # Input size for DNC
    #output_size = seq_len * d_model  # Output size for DNC
    """num_reads = config['DNC_num_reads']
    word_size = config['DNC_word_size']
    additional_size = num_reads * word_size
    input_size = (seq_len + 1) * d_model + additional_size  # Adjusted input size
      """    
    #input_size = (seq_len +1) * d_model #+ int(DNC_hidden_size / 3) # Input size for DNC
    #output_size = (seq_len +1) * d_model  # Output size for DNC    
    input_size = seq_len  * d_model #+ int(DNC_hidden_size / 3) # Input size for DNC
    output_size = seq_len  * d_model #+ int(DNC_hidden_size / 3) # Input size for DNC
    #input_size = seq_len * seq_len  # Input size for DNC
    #output_size = seq_len * seq_len  # Output size for DNC
    #input_size = d_model  # Input size for DNC
    #output_size = d_model  # Output size for DNC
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
    
#Encodings are added to emebdded vectors, 
#simply cocntenated, to encode positon in input
#d_model is size of psoitonal encoidng,seq_len: max length of sentence, 
#dropout: to make it less overfit (why?)
    #size: seq_len X dmodel
    #fo for each token/word a full embedding vector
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



#input matrix covnerted to three matrices, QKV, same shape as input
#time three w matrixed, results in three matrices
#seqXd_model X d_modelxd_model -> seq, d_model
#we then split those into h molar matrices, along embedding dminesions
#each is seq long
#h = number of attneiton heads
#each head will have access to full sentence, but different part of embedding of each word
#we apply the attention to each ofthese smaller matrices using this formula which will give us smaller matrices as a result 
#then we combine them back so we can cut them back just like the paper says 
#so concatenation of head 1 up to head Edge 
#and finally we multiply it by w o to get the multi-head attention output 
#which again is a Matrix 
#Matrix that has the same Dimension as the input Matrix as you can see it's the output of the multihead attention is also seq by D_model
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

            # Expand the original mask to match [batch_size, 1, expanded_seq_len, expanded_seq_len]
            """if mask.shape[-1] < expanded_seq_len:
                if mask.shape[-2] != mask.shape[-1]:
                    # Create the expanded part with ones for immediate attention
                    new_mask_addition = torch.ones(mask.shape[0], 1, 1, expanded_seq_len - mask.shape[-1], device=mask.device)
                    
                    print("mask shape:", mask.shape)
                    print("new_mask_addition shape:", new_mask_addition.shape)

                    # Concatenate along the sequence length dimension
                    mask = torch.cat((mask, new_mask_addition), dim=-1)  # Shape: [batch_size, 1, 1, expanded_seq_len]

                    # Make the mask square by adding rows for the new memory positions
                    new_mask_addition_2 = torch.ones(mask.shape[0], 1, expanded_seq_len - mask.shape[-1], expanded_seq_len, device=mask.device)
                    print("new_mask_addition_2 shape:", new_mask_addition_2.shape)

                    mask = torch.cat((mask, new_mask_addition_2), dim=-2)  # Final shape: [batch_size, 1, expanded_seq_len, expanded_seq_len]
"""
            """# Only expand mask if its size is less than the expanded sequence length
            if mask.shape[-1] < expanded_seq_len:
                # Create the expanded part with ones for immediate attention
                new_mask_addition = torch.ones(
                    mask.shape[0], 1, 1, expanded_seq_len - mask.shape[-1], device=mask.device
                )
                print("mask shape:", mask.shape)
                print("new_mask_addition shape:", new_mask_addition.shape)

                # Concatenate new_mask_addition to make mask's last dimension match expanded_seq_len
                mask = torch.cat((mask, new_mask_addition), dim=-1)

                # Create a new mask for the rows, only if the sequence length needs expansion
                additional_memory_size = expanded_seq_len - mask.shape[-1]
                if additional_memory_size > 0:
                    new_mask_addition_2 = torch.ones(
                        mask.shape[0], 1, additional_memory_size, expanded_seq_len, device=mask.device
                    )
                    print("new_mask_addition_2 shape:", new_mask_addition_2.shape)

                    mask = torch.cat((mask, new_mask_addition_2), dim=-2)

            # Now `mask` should match the required dimensions and can be applied to attention_scores
            attention_scores.masked_fill_(mask == 0, -1e9)"""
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
        # (batch, h, seq_len, seq_len) --> (batch, h, seq_len, d_k)
        # return attention scores which can be used for visualization
        #Weighted values are computed as:
        return (attention_scores @ value), attention_scores
    
    #mask: reudces attentions core between twow rods we want to not have attention
    #to small vlaue beofre softmax, thus way attention score becomes essentially zero
    #just applies -1e9 to fields, softma
    #eg for futrue words or for padding words to fill seq length
    def forward(self, q, k, v, mask):

        query = self.w_q(q) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        key = self.w_k(k) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        value = self.w_v(v) # (batch, seq_len, d_model) --> (batch, seq_len, d_model)

        # Update internal states to match current batch size
        #self.dnc.init_state(query.shape[0]) 

        h_q, h_k, h_v = self.dnc.get_cell_state_parts()
        """print("query shape:", query.shape)
        print("h_q shape:", h_q.shape)
        query = query + h_q
        key = key + h_k
        value = value + h_v"""
        #print(f"DNC get_cell_state_parts - h_q version {h_q._version}, h_k version {h_k._version}, h_v version {h_v._version}")

        # Adjust h_q, h_k, h_v from [1, batch_size, d_model] to [batch_size, 1, d_model]
        h_q = h_q.permute(1, 0, 2)  # Shape: [batch_size, 1, d_model]
        h_k = h_k.permute(1, 0, 2)  # Shape: [batch_size, 1, d_model]
        h_v = h_v.permute(1, 0, 2)  # Shape: [batch_size, 1, d_model]

        # Check batch size and slice h_q, h_k, h_v to match the batch size of query, key, value
        """if h_q.size(0) != query.size(0):
            h_q = h_q[:query.size(0), :, :]
            h_k = h_k[:key.size(0), :, :]
            h_v = h_v[:value.size(0), :, :]"""

        # Concatenate along the sequence length dimension (dimension 1)
        try:
            query = torch.cat((query, h_q), dim=1)  # Shape: [batch_size, seq_len + 1, d_model]
        except Exception:
            print("query shape", query.shape)
            print("key shape", key.shape)
            print("value shape", value.shape)
            print("h_q shape", h_q.shape)
        key = torch.cat((key, h_k), dim=1)      # Shape: [batch_size, seq_len + 1, d_model]
        value = torch.cat((value, h_v), dim=1)  # Shape: [batch_size, seq_len + 1, d_model]

        #we split mebeddings here?
        #h * d_k = d_model
        #we trasnposne for h to be second dimension
        #that way each head will see seq length x d_k
        #each head sees each aprt of sentence but only as aprt of mebedding?
        # (batch, seq_len, d_model) --> (batch, seq_len, h, d_k) --> (batch, h, seq_len, d_k)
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



        #flattened_attention = x.view(batch_size, -1).unsqueeze(0).to(device)
        #log_memory_summary(1, "Model", "before DNC")

        #print(f"{datetime.now().strftime('%H:%M:%S')}: Before DNC")

        #Detach DNC state between batches
        #self.dnc.detach_state()


        #Run dnc with every attention calcualtion. Takes a long time.
        """try:
            #self.dnc(flattened_attention)
            self.dnc(x)
        except Exception as e:
            print("Exception occurred:", e)
            print("current_seq_len",current_seq_len)
            print("target_seq_len",target_seq_len)
            print("attention_scores:", x.shape)
            print("batch_size:", batch_size)
            #print("num_heads:", num_heads)
            #print("seq_len:", seq_len)
            #pdb.set_trace() # Enter the debugger here"""
        #print(f"{datetime.now().strftime('%H:%M:%S')}: After DNC")

        #log_memory_summary(1, "Model", "after DNC")
	    
        # Multiply by Wo
        # (batch, seq_len, d_model) --> (batch, seq_len, d_model)  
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
        #called self attention ebcause key, value and query are all x, the input
        #that way each word of sentenc eis itneractign with all toehr words
        #attention suually input and output, here onyl inputs
        #later: queries coming formd ecoder use keys and vlaues from encoder
        #called cross attention
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connections[1](x, self.feed_forward_block)

        """batch_size, current_seq_len, d_model_dim = x.shape
        #print("x shape",x.shape)

        # Retrieve values from config and tokenizer
        target_seq_len = self.self_attention_block.config['max_sequence_length']  # Expected sequence length from config
        padding_token_id = self.self_attention_block.tokenizer.token_to_id('[PAD]')  # Get padding token ID from the tokenizer

        # Check the current sequence length
        batch_size, current_seq_len, d_model_dim = x.shape

        # If x is shorter than the target sequence length, pad it along the sequence dimension
        if current_seq_len <= target_seq_len:
            #plus whatever size the dnc cell state has, +1 onyl for testign
            padding_amount = target_seq_len +1 - current_seq_len
            # Create padding tensor with the correct dimensions and fill with padding token ID
            padding_tensor = torch.full((batch_size, padding_amount, d_model_dim), padding_token_id, device=x.device)
            x = torch.cat((x, padding_tensor), dim=1)  # Concatenate padding to the end of each sequence

        self.self_attention_block.dnc(x)"""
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

    #src_mask from encoder, for input
    #tgt_mask,t arget maks, fromd ecoder, fort ergat
    #he says they are speerate because twio different langugaes
    #I must test if that won't work for chat/prompts
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connections[2](x, self.feed_forward_block)

        """batch_size, current_seq_len, d_model_dim = x.shape
        #print("x shape",x.shape)

        # Retrieve values from config and tokenizer
        target_seq_len = self.self_attention_block.config['max_sequence_length']  # Expected sequence length from config
        padding_token_id = self.self_attention_block.tokenizer.token_to_id('[PAD]')  # Get padding token ID from the tokenizer

        # Check the current sequence length
        batch_size, current_seq_len, d_model_dim = x.shape

        # If x is shorter than the target sequence length, pad it along the sequence dimension
        if current_seq_len <= target_seq_len:
            #plus whatever size the dnc cell state has, +1 onyl for testign
            padding_amount = target_seq_len +1 - current_seq_len
            # Create padding tensor with the correct dimensions and fill with padding token ID
            padding_tensor = torch.full((batch_size, padding_amount, d_model_dim), padding_token_id, device=x.device)
            x = torch.cat((x, padding_tensor), dim=1)  # Concatenate padding to the end of each sequence

        self.self_attention_block.dnc(x)"""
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
    
#src_embed, tgt_embed_ embeddingas for didferent languages. 
#I suppsoe Ic an jsut inut the same one if I trian on english?
#or maybe there is multilangugae embedding?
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


        """# Initialize DNC
        seq_len = config['max_sequence_length']
        d_model = config['embedding_size']
        
        controller_config = {
            'hidden_size': config['DNC_hidden_size'],
            'num_layers': config['DNC_num_layers']
        }
        
        memory_config = {
            'memory_size': config['DNC_memory_size'],
            'word_size': config['DNC_word_size'],
            'num_reads': config['DNC_num_reads'],
            'num_writes': config['DNC_num_writes']
        }
        
        self.dnc = DNC(
            input_size=seq_len * d_model,
            output_size=seq_len * d_model,
            controller_config=controller_config,
            memory_config=memory_config,
            device=device,
            Controller=nn.LSTM
        )"""
    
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
#he says we can use the same structure for every task, not jsut trasnaltion
#tgt seq length? How do we know that before?
#N decoder and encoder blocks. Always the same?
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
    

    """print(f"Source Vocabulary Size: {src_vocab_size}")
    print(f"Target Vocabulary Size: {tgt_vocab_size}")
    print(f"Source Sequence Length: {src_seq_len}")
    print(f"Target Sequence Length: {tgt_seq_len}")
    print(f"Model Dimension (d_model): {d_model}")
    print(f"Number of Encoder Layers (N): {N}")
    print(f"Number of Attention Heads (h): {h}")
    print(f"Dropout Rate: {dropout}")
    print(f"Feedforward Dimension (d_ff): {d_ff}")
    print(f"Attention Type: {attention_type}")
    print(f"Positional Encoding Type: {positional_encoding_type}")"""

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