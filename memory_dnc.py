# dnc.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import get_config

#from training_configs import *

from memory import Memory

def log_memory_summary(step, phase, stage):
    if torch.cuda.is_available():
        summary = torch.cuda.memory_summary()
        print(f"Memory Summary at Step {step} - {phase} {stage}:\n{summary}\n")


class DNC(nn.Module):

    def __init__(self, input_size, output_size, controller_config, device, memory_config, tgt_tokenizer,
                 max_iterations=10, decision_threshold=0.5, Controller=nn.LSTM):
        super().__init__()

        self.device = device
        self.max_iterations = max_iterations  # Maximum number of iterations
        self.decision_threshold = decision_threshold  # Threshold for the decision gate

        self.config = get_config()

        self.tgt_tokenizer = tgt_tokenizer

        # Initialize memory
        self.memory = Memory(**memory_config, device=self.device)
        
        # First add read vectors' size to controller's input_size
        self.input_size = input_size + \
            self.memory.num_reads * self.memory.word_size
        # Now initialize controller
        self.controller = Controller(self.input_size, **controller_config)

        # Initialize state of DNC
        #Batch size must be taken form config since input is not yet available.
        #For first batchv alue, htis should be okay
        self.init_state(get_config()['batch_size'])

        # Define interface layers
        self.interface_layer = DNC_InterfaceLayer(
            self.controller.hidden_size,
            self.memory.num_writes,
            self.memory.num_reads,
            self.memory.word_size,
        )

        # Define output layer
        self.output_size = output_size
        pre_output_size = self.controller.hidden_size + \
            self.memory.num_reads * self.memory.word_size
        self.output_layer = nn.Linear(pre_output_size, self.output_size)

        # Add decision gate layer
        self.decision_gate_layer = nn.Linear(pre_output_size, 1)

    def init_state(self, batch_size):
        """
        Initialize the state of the DNC.
        """
        # Initialize controller's state
        num_layers = self.controller.num_layers
        hidden_size = self.controller.hidden_size
        #print("hidden_size",hidden_size)
        self.controller_state = (
            torch.zeros(num_layers, batch_size, hidden_size, device=self.device),
            torch.zeros(num_layers, batch_size, hidden_size, device=self.device)
        )
        #print("controller_state",self.controller_state[0].shape)

        # Initialize read_words state
        self.read_words = torch.zeros(batch_size,
            self.memory.num_reads, self.memory.word_size).to(self.device)
        
        # Initialize memory state
        self.memory.init_state(batch_size)

    def detach_state(self):
        """
        Detach the state of the DNC from the computation graph.
        """
        self.controller_state = (
            self.controller_state[0].detach(),
            self.controller_state[1].detach()
        )
        self.read_words.detach_()
        self.memory.detach_state()


    def debug(self):
        """
        Prints helpful information about the DNC for debugging.
        """
        self.memory.debug()

    def get_cell_state_parts(self):
        """
        Splits the cell state of the LSTM controller into three equal parts.
        
        Returns:
            h_q, h_k, h_v (torch.Tensor): Three parts of the cell state.
        """
        
        # Get the cell state from the controller's state
        _, cell_state = self.controller_state  # cell_state is c_t in (h_t, c_t)
        hidden_size = cell_state.size(-1)
        assert hidden_size % 3 == 0, "Cell state size must be divisible by 3"
        
        # Compute the size of each part
        part_size = hidden_size // 3
        
        # Split the cell state into three parts along the last dimension
        h_q, h_k, h_v = torch.split(cell_state.to(self.device), part_size, dim=-1)
        return h_q, h_k, h_v

    """def forward(self, inputs):
        return inputs"""
    
    def forward(self, inputs):

         # Flatten x and send to the DNC
        batch_size, current_seq_len, d_model_dim = inputs.shape

        # Flatten the inputs to process as a single input step
        batch_size, sequence_length, embedding_size = inputs.size()
        inputs = inputs.view(batch_size, -1).to(self.device)  # Shape: (batch_size, sequence_length * embedding_size)

        """
        Forward pass of the DNC with "thinking loop".

        Args:
            inputs (torch.Tensor): Input tensor of shape (batch_size, sequence_length * embedding_size).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, sequence_length, output_size).
        """

        # Initialize ponder time (optional, for tracking thinking steps)
        cumulative_ponder_time = torch.zeros(batch_size, device=self.device)

        # Initialize a default decision gate as "open"
        decision_gates = torch.ones(batch_size, device=self.device)

        # Detach state if needed once per batch (optional)
        # self.detach_state()

        # Loop for iterative processing
        current_input = inputs
        final_output = None  # To store the final output after loop termination

        #with loop

        #for iteration in range(1):
        for iteration in range(self.max_iterations):
            controller_input = torch.cat([current_input, self.read_words.view(batch_size, -1)], dim=1).unsqueeze(0)

            # Controller forward pass
            controller_output, _ = self.controller(controller_input, self.controller_state)
            controller_output = controller_output.squeeze(0)  # Remove the added sequence dimension

            # Interface layer and memory update
            interface = self.interface_layer(controller_output)

            # Memory update
            self.read_words = self.memory.update(interface, batch_size)

            # Compute pre-output
            pre_output = torch.cat([controller_output, self.read_words.view(batch_size, -1)], dim=1)
            output = self.output_layer(pre_output)

            # Update final_output to the most recent output
            final_output = output

            # Compute decision gate for each batch item (used solely as a termination condition)
            decision_gate = torch.sigmoid(self.decision_gate_layer(pre_output)).squeeze(-1)  # Shape: (batch_size,)

            # Track ponder time (optional, if needed)
            cumulative_ponder_time += decision_gate

            # Update the decision gates for exit condition
            decision_gates = decision_gate

            # Check if all decision gates are below the threshold to exit early
            if torch.all(decision_gates < self.decision_threshold):
                break

            # Prepare for next iteration: pass the current output back as the next input
            current_input = output

        # Reshape final output to (batch_size, sequence_length, embedding_size) if needed
        final_output = final_output.view(batch_size, sequence_length, embedding_size)

        return final_output #, cumulative_ponder_time  # Optionally return ponder time or other diagnostic data

        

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
        # Define the layer and the desired view of the output
        self.layer = nn.Linear(input_size, output_size)
        self.output_view = output_view


    def forward(self, x):
        # -1 because we assume batch dimension exists
        return self.layer(x).view(-1, *self.output_view)
