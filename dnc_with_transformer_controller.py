import torch
import torch.nn as nn
import torch.nn.functional as F
from config import get_config

from memory import Memory

def log_memory_summary(step, phase, stage):
    if torch.cuda.is_available():
        summary = torch.cuda.memory_summary()
        print(f"Memory Summary at Step {step} - {phase} {stage}:\n{summary}\n")


class DNC(nn.Module):

    def __init__(self, d_model, input_size, output_size, controller_config, device, memory_config, tgt_tokenizer=None,
                 max_iterations=10, decision_threshold=0.5, Controller=None):
        super().__init__()

        self.device = device
        self.max_iterations = max_iterations  # Maximum number of iterations
        self.decision_threshold = decision_threshold  # Threshold for the decision gate

        self.config = get_config()

        # tgt_tokenizer is now optional
        self.tgt_tokenizer = tgt_tokenizer

        # Initialize memory
        self.memory = Memory(**memory_config, device=self.device)

        # Add read vectors' size to controller's input_size
        # Input for controller is suppoed to be the output of outer transfomer plus the data read form memory
        self.controller_d_model = d_model
      
        num_layers = controller_config.pop('num_layers')

        encoder_layer = nn.TransformerEncoderLayer(d_model = self.controller_d_model,**controller_config)

        # Build the encoder with specified number of layers
        self.controller = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.init_state(self.config['batch_size'], input_size, self.controller_d_model)

        # Define interface layers
        self.interface_layer = DNC_InterfaceLayer(
            output_size,
            self.memory.num_writes,
            self.memory.num_reads,
            self.memory.word_size,
        )

        # Define output layer
        self.output_size = output_size
        pre_output_size = self.controller_d_model #+ self.memory.num_reads * self.memory.word_size
        self.output_layer = nn.Linear(pre_output_size, self.output_size)

        # Add decision gate layer
        self.decision_gate_layer = nn.Linear(pre_output_size, 1)
        
        # Additional learned projections for Q, K, V
        self.query_proj = nn.Linear(self.controller_d_model, self.controller_d_model)
        self.key_proj   = nn.Linear(self.controller_d_model, self.controller_d_model)
        self.value_proj = nn.Linear(self.controller_d_model, self.controller_d_model)

        self.sequence_to_vector = nn.Linear(self.controller_d_model, output_size)
    
        self.read_collapse_proj = nn.Linear(self.controller_d_model, self.controller_d_model)  # maps pooled vector back into embedding space

        self.controller_state_proj = nn.Linear(self.controller_d_model, self.controller_d_model)

    def init_state(self, batch_size, input_size,controller_d_model):
        """
        Initialize the state of the DNC.
        """
        # Simulated controller state using transformer (we'll just hold it for compatibility)
        #self.controller_state = torch.zeros(batch_size, self.controller_d_model, device=self.device)
        self.controller_state = torch.zeros(batch_size,controller_d_model, device=self.device)
        print("self.controller_state",self.controller_state.shape)
        # Initialize read_words state
        self.read_words = torch.zeros(batch_size, self.memory.num_reads, self.memory.word_size).to(self.device)

        # Initialize memory state
        self.memory.init_state(batch_size)

    def detach_state(self):
        """
        Detach the state of the DNC from the computation graph.
        """
        self.controller_state = self.controller_state.detach()
        self.read_words.detach_()
        self.memory.detach_state()

    def debug(self):
        """
        Prints helpful information about the DNC for debugging.
        """
        self.memory.debug()

    def get_cell_state_parts(self):
        """
        Projects controller state into three parts matching the transformer's d_model.
        """
        #print("self.controller_state",self.controller_state.shape)
        projected_q = self.query_proj(self.controller_state)  # (batch, d_model)
        projected_k = self.key_proj(self.controller_state)    # (batch, d_model)
        projected_v = self.value_proj(self.controller_state)  # (batch, d_model)
    
        return projected_q, projected_k, projected_v

    """def forward(self, inputs):
        return inputs"""
    def fuse_reads_into_sequence(self, controller_output, seq_len):
        """
        Collapse read-head tokens into a memory vector and fuse back into sequence tokens.

        Args:
            controller_output (torch.Tensor): shape (B, seq_len + R, D)
            seq_len (int): original input sequence length

        Returns:
            final_output (torch.Tensor): shape (B, seq_len, D)
        """
        B, S_plus_R, D = controller_output.shape
        R = S_plus_R - seq_len
        assert R >= 0, "Controller output shorter than sequence length!"

        # Split sequence tokens and read-head tokens
        seq_tokens = controller_output[:, :seq_len, :]   # (B, S, D)
        read_tokens = controller_output[:, seq_len:, :]  # (B, R, D)

        if R > 0:
            # Pool read tokens into a single vector
            memory_vector = read_tokens.mean(dim=1)       # (B, D)
            memory_vector = self.read_collapse_proj(memory_vector)  # (B, D)

            # Broadcast memory vector across sequence length
            memory_broadcast = memory_vector.unsqueeze(1).expand(-1, seq_len, -1)  # (B, S, D)

            # Fuse with sequence tokens
            final_output = seq_tokens + memory_broadcast  # (B, S, D)
        else:
            # No read tokens, just return sequence tokens
            final_output = seq_tokens

        return final_output
    
    def update_controller_state(self, controller_output):
        """
        Collapse (B, S, D) controller_output into a controller state (B, controller_d_model).
        """
        # Mean pooling across sequence
        pooled = controller_output.mean(dim=1)   # (B, D)

        # Project to controller_d_model
        new_state = self.controller_state_proj(pooled)  # (B, controller_d_model)

        return new_state

    def forward(self, inputs):

         # Flatten x and send to the DNC
        batch_size, current_seq_len, d_model_dim = inputs.shape
        
        # Flatten the inputs to process as a single input step
        batch_size, sequence_length, embedding_size = inputs.size()
        #inputs = inputs.view(batch_size, -1).to(self.device)  # Shape: (batch_size, sequence_length * embedding_size)
        inputs.to(self.device)  # Shape: (batch_size, sequence_length * embedding_size)
        #print("inputs shape after flatten",inputs.shape)

        """
        Forward pass of the DNC with "thinking loop".

        Args:
            inputs (torch.Tensor): Input tensor of shape (batch_size, sequence_length * embedding_size).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, sequence_length, output_size).
        """

        decision_gates = torch.ones(batch_size, device=self.device)

        # Loop for iterative processing
        current_input = inputs
        final_output = None  # To store the final output after loop termination

        #with loop

        #for iteration in range(1):
        for iteration in range(self.max_iterations):
            controller_input = torch.cat([current_input, self.read_words], dim=1)
            controller_output = self.controller(controller_input)  # (1, batch, d_model)
            controller_output = controller_output.squeeze(0)  # Shape: (batch, d_model)

            # Simulate cell state using the controller output (to keep it consistent across steps)
            self.controller_state = self.update_controller_state(controller_output).detach()

            #Prepare simulated hidden state for Memory interface
            # Mean pooling
            pooled = controller_output.mean(dim=1)  # (B, d_model)

            # Projection
            self.sim_hidden_state = self.sequence_to_vector(pooled)  # (B, interface_d_model)
            #print("self.sim_hidden_state",self.sim_hidden_state.shape)
            # Interface layer and memory update
            interface = self.interface_layer(self.sim_hidden_state)
            #interface = self.interface_layer(self.controller_state)

            # Memory update
            self.read_words = self.memory.update(interface, batch_size)

            controller_output = torch.cat([controller_output, self.read_words], dim=1)
            final_output = controller_output
            decision_gate = torch.sigmoid(self.decision_gate_layer(controller_output)).squeeze(-1)  # Shape: (batch_size,)
            decision_gates = decision_gate

            # Check if all decision gates are below the threshold to exit early
            if torch.all(decision_gates < self.decision_threshold):
                break

            # Prepare for next iteration: pass the current output back as the next input
            current_input = controller_output
            #current_input = output

        # Reshape final output to (batch_size, sequence_length, embedding_size) if needed
        #final_output = final_output.view(batch_size, sequence_length, d_model_dim)
        final_output =  self.fuse_reads_into_sequence(final_output,sequence_length)
        return final_output  #, cumulative_ponder_time  # Optionally return ponder time or other diagnos


class DNC_InterfaceLayer(nn.Module):
    """
    The interface layer of the DNC.
    Simply applies linear layers to the hidden state of the controller.
    Each linear layer is associated with an interface vector,
    as described in the paper. The output is reshaped accordingly in LinearView,
    and activations are applied depending on the type of interface vector.
    """
    def __init__(self, input_size, num_writes, num_reads, word_size):
        super().__init__()
        #print("d_model interface",input_size)
        # Read and write keys and their strengths.
        self.read_keys       = LinearView(input_size, [num_reads, word_size])
        self.read_strengths  = LinearView(input_size, [num_reads])
        self.write_keys      = LinearView(input_size, [num_writes, word_size])
        self.write_strengths = LinearView(input_size, [num_writes])
        # Erase and write (i.e. overwrite) vectors.
        self.erase_vectors   = LinearView(input_size, [num_writes, word_size])
        self.write_vectors   = LinearView(input_size, [num_writes, word_size])
        # Free, allocation, and write gates.
        self.free_gate       = LinearView(input_size, [num_reads])
        self.allocation_gate = LinearView(input_size, [num_writes])
        self.write_gate      = LinearView(input_size, [num_writes])
        # Read modes (forward + backward for each write head,
        # and one for content-based addressing).
        num_read_modes = 1 + 2 * num_writes
        self.read_modes = LinearView(input_size, [num_reads, num_read_modes])
        

    def forward(self, x):
        #print("x inf orward", x.shape)
        #print("self.free_gate(x)",self.free_gate(x).shape)
        #print("torch.sigmoid(self.free_gate(x))",torch.sigmoid(self.free_gate(x)).shape)
        return {
            "read_keys":       self.read_keys(x),
            "read_strengths":  self.read_strengths(x),
            "write_keys":      self.write_keys(x),
            "write_strengths": self.write_strengths(x),
            "erase_vectors":   torch.sigmoid(self.erase_vectors(x)),
            "write_vectors":   torch.sigmoid(self.write_vectors(x)),
            "free_gate":       torch.sigmoid(self.free_gate(x)),
            "allocation_gate": torch.sigmoid(self.allocation_gate(x)),
            "write_gate":      torch.sigmoid(self.write_gate(x)),
            "read_modes":      F.softmax(self.read_modes(x), dim=2),
        }


class LinearView(nn.Module):
    """
    Similar to linear, except that it outputs a tensor with size `dim`.
    It is assumed that the first dimension is the batch dimension.
    """
    def __init__(self, input_size, output_view):
        super().__init__()
        # Calculate output size (just the product of dims in output_view)
        output_size = 1
        for dim in output_view: output_size *= dim
        self.layer = nn.Linear(input_size, output_size)
        self.output_view = output_view

    def forward(self, x):
        return self.layer(x).view(-1, *self.output_view)
