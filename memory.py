import torch
import torch.nn as nn
import torch.nn.functional as F

#from training_configs import *
from config import get_config

"""
Memory.
"""
class Memory:
    def __init__(self, device, memory_size=128, word_size=20, num_writes=1, num_reads=1):
        # Initialize memory parameters sizes
        self.memory_size = memory_size
        self.word_size = word_size
        self.num_writes = num_writes
        self.num_reads = num_reads
        self.device = device  # Add device parameter
        
        # Initialize state of memory
        #Batch size must be taken form config since input is not yet available.
        #For first batchv alue, htis should be okay
        self.init_state(get_config()['batch_size'])


    def init_state(self, batch_size):
        self.memory_data = torch.zeros(batch_size, self.memory_size, self.word_size, device=self.device)
        self.read_weights = torch.zeros(batch_size, self.num_reads, self.memory_size, device=self.device)
        self.write_weights = torch.zeros(batch_size, self.num_writes, self.memory_size, device=self.device)
        self.precedence_weights = torch.zeros(batch_size, self.num_writes, self.memory_size, device=self.device)
        self.link = torch.zeros(batch_size, self.num_writes, self.memory_size, self.memory_size, device=self.device)
        self.usage = torch.zeros(batch_size, self.memory_size, device=self.device)

    def detach_state(self):
        self.memory_data.detach_()
        self.read_weights.detach_()
        self.write_weights.detach_()
        self.precedence_weights.detach_()
        self.link.detach_()
        self.usage.detach_()


    def debug(self):
        """
        Debug memory.
        """
        print("-----------------------------------")
        print(self.memory_data[0, ...])
        print()


    def content_based_address(self, memory_data, keys, strengths):
        """
        Content-based addressing.
        Returns the content-based weights for each head.

        First, find the vector of cosine similarities between the key and the words
        in memory, for each head. After that, we simply do a weighted softmax on
        the similarity using `strengths` as the weight.
        The arguments have dimensions as follows:
        `memory_data`: (self.batch_size, memory_size, word_size)
        `keys`:        (self.batch_size, num_heads, word_size)
        `strengths`:   (self.batch_size, num_heads)
        The returned weights have a dimension of (self.batch_size, num_heads, memory_size).
        """

	# Ensure tensors are on the same device
        memory_data = memory_data.to(self.device)
        keys = keys.to(self.device)
        strengths = strengths.to(self.device)

        # For each head, find cosine similarity of the word for that head
        # with each word in memory -> _, num_heads, memory_size, word*word.
        cosine_similarity = F.cosine_similarity(
            keys.unsqueeze(dim=2), memory_data.unsqueeze(dim=1), 
            dim=3, eps = get_config()['epsilon'])

        # Transform strengths using the oneplus(x) function.
        strengths = 1 + F.softplus(strengths).unsqueeze(dim=2)

        # Get the content-based weights using the weighted softmax method
        content_weights = F.softmax(cosine_similarity * strengths, dim=2)

        return content_weights


    def update(self, interface,batch_size):
        """
        Updates the current state of the memory. Returns the words read by memory.
        NOTE: the state variables of the memory in `self` should always be
        the previous states until `update()` is done. If a current state
        is needed in an update-subroutine, then it should be passed to it.

        Args:
        `Interface` is a dictionary of of tensors that describe how the memory
        should be updated and how the data should be retrieved and written.

        The names of each tensor in the interface is
        the following (batch dimension not included):
             names                 dim
        1) read_keys          (num_reads, word_size)
        2) read_strengths     (num_reads)
        3) write_keys         (num_writes, word_size)
        4) write_strengths    (num_writes)
        5) erase_vectors      (num_writes, word_size)
        6) write_vectors      (num_writes, word_size)
        7) free_gate          (num_reads)
        8) allocation_gate    (num_writes)
        9) write_gate         (num_writes)
        T) read_modes         (num_reads, num_read_modes)

        A memory update also updates the internal state of the memory.
        The state of the memory contains (batch dimension not included):
                names                 dim
        1) memory_data        (memory_size, word_size)
        2) read_weights       (num_reads, memory_size)
        3) write_weights      (num_writes, memory_size)
        4) precedence_weights (num_writes, memory_size)
        5) link               (num_writes, memory_size, memory_size)
        6) usage              (memory_size)

        A memory update can be divided into these steps:
        1) Read interface vector (the tensors are passed by DNC).
        2) Update current usage using free_gate.
        3) Find allocation weighting by using the usage vector
            and the content-based weightings for the write heads.
        4) Calculate write_weights by finding a write content weighting first,
            by using content-based addressing function C for the weight_keys.
            Next, we use write_gate, allocation_gate, allocation weightings,
            and write content weightings to find write_weights.
        5) Update memory by using erase_vectors and write_vectors.
        6) Update link matrix. See `update_linkage()` for more details.
        7) Calculate content-based read addresses,
            and then update read weights, which depends on content-addressing
            as well as link matrix (forward/backward linkage read weights).
            We interpolate between these three modes to get the final read weights.
        8) Update the state of the DNC (note that `self` still has `t-1` state).
        9) Return the words read from memory by the read heads.
        """

        # Calculate the next usage
        usage_t = self.update_usage(interface["free_gate"].to(self.device))

        # Calculate the content-based write addresses
        write_content_weights = self.content_based_address(self.memory_data,
            interface["write_keys"].to(self.device), interface["write_strengths"].to(self.device))
        # Find the next write weightings using the updated usage
        write_weights_t = self.update_write_weights(usage_t,
            interface["write_gate"].to(self.device), interface["allocation_gate"].to(self.device),
            write_content_weights,batch_size)

        # Write/erase to memory using the write weights we just got
        memory_data_t = self.update_memory_data(write_weights_t,
            interface["erase_vectors"].to(self.device), interface["write_vectors"].to(self.device))

        # Update the link matrix and the precedence weightings
        link_t, precedence_weights_t = self.update_linkage(write_weights_t)

        # Calculate the content-based read addresses (note updated memory)
        read_content_weights = self.content_based_address(memory_data_t,
            interface["read_keys"].to(self.device), interface["read_strengths"].to(self.device))
        # Find the next read weights using linkage matrix
        read_weights_t = self.update_read_weights(link_t,
            interface["read_modes"].to(self.device), read_content_weights)

        # Update state of memory and return read words
        self.usage = usage_t
        self.write_weights = write_weights_t
        self.memory_data = memory_data_t
        self.link = link_t
        self.precedence_weights = precedence_weights_t
        self.read_weights = read_weights_t

        # Return the new read words for each read head from new memory data
        return read_weights_t @ memory_data_t


    def update_usage(self, free_gate):

        free_gate = free_gate.to(self.device)

        """
        Calculates and returns the next/current `usage`.

        Takes `free_gate` from the `interface` vector as an input, and also uses
        previous `write_weights`, previous `read_weights`, and previous `usage`.
        Assumes that the memory has the previous states stored in `self` directly.
        Note that all the mutliplications here are element-wise.
        """

        # First find the aggregate write weights of all write heads per memory cell.
        # This is in case there are more than one write head (i.e. num_writes > 1).
        cell_write_weights = 1 - torch.prod(1 - self.write_weights, dim=1)

        usage_after_writes = self.usage + (1 - self.usage) * cell_write_weights

        free_read_weights = free_gate.unsqueeze(dim=-1) * self.read_weights

        # Next, we calculate psi, which is interpreted as a memory retention vector.
        psi = torch.prod(1 - free_read_weights, dim=1)

        # Finally, we calculate the next usage as defined in the paper.
        usage = usage_after_writes * psi

        return usage


    def update_write_weights(self,
        usage, write_gate, allocation_gate, write_content_weights, batch_size):
        write_gate = write_gate.to(self.device)
        allocation_gate = allocation_gate.to(self.device)
        usage = usage.to(self.device)
        write_content_weights = write_content_weights.to(self.device)
        """
        Calculates and returns the next/current `write_weights`.
        It's pretty similar to the one in DeepMind's code.

        Takes the updated usage, the write gate, the allocation gate, and the
        write content weights (to find the complete write weights).
        The updated usage is used here to find `phi` and allocation weightings.
        """

        # Find the allocation weights
        write_allocation_weights = self.write_allocation_weights(
            write_gate * allocation_gate, usage, batch_size)

        # Add a dimension to gates for scalar multiplication along memory cells
        write_gate = write_gate.unsqueeze(dim=-1)
        allocation_gate =  allocation_gate.unsqueeze(dim=-1)

        # Calculate `write_weights` using allocation and content-based weights
        write_weights = write_gate * (allocation_gate * write_allocation_weights +
                            (1 - allocation_gate) * write_content_weights)

        return write_weights


    def write_allocation_weights(self, write_alloc_gates, usage,batch_size):
        """
        Calculates and returns the write weights due to allocation.
        The returned tensor will have size of (self.batch_size, num_writes, memory_size).
        This function is pretty identical to the one in DeepMind's code.
        `write_alloc_gates` is simply the product of `write_gate` and `allocation_gate`.
        It is used, along with `usage`, in case there is more than one write head.

        For more than one write head, the code from DeepMind does what they call a
        "simulated new usage", where it takes into account where the previous write
        heads are writing, and update its own usage based on that. This implies that
        there is some sort of precedence or ordering among the write heads.
        """

        # Add a dimension so that when we index the write head, we get
        # a tensor of size (self.batch_size, 1) to multiply it with allocation weights.
        write_alloc_gates = write_alloc_gates.to(self.device).unsqueeze(dim=-1)
        usage = usage.to(self.device)

        write_allocation_weights = []
        for i in range(self.num_writes):
            # Get allocation weights per write head and add it to the big list
            write_allocation_weights.append(self.allocation(usage, batch_size))
            # This is the "simulated new usage" thing. Note that usage can only
            # further increase due to the ith (and previous) write head activity.
            usage += (1 - usage) * write_alloc_gates[:, i, :] * write_allocation_weights[i]

        # Stack allocation weights into one tensor and return
        return torch.stack(write_allocation_weights, dim=1)


    def allocation(self, usage, batch_size):
        """
        Sort of a subroutine that runs in `update_write_weights(...)`.
        Returns the allocation weightings for one write head given the usage.
        Note that `allocation_weights_per_write` has the same size as `usage`.
        """
        usage = usage.to(self.device)
        usage = get_config()['epsilon'] + (1 - get_config()['epsilon']) * usage  # Avoid very small values

        # Sort `usage` and get keep its original indices in `phi`.
        #sorted_usage, phi = self.usage.sort()
        sorted_usage, phi = usage.sort()

        # We will add this `one` before the `sorted_usage`.
        #one = torch.ones(get_config()['batch_size'], 1, device=self.device)
        one = torch.ones(batch_size, 1, device=self.device)
        
        #print(f"Shape of 'one' tensor: {one.shape}")  # Should be (batch_size, 1)
        #print(f"Shape of 'sorted_usage' tensor: {sorted_usage.shape}")  # Should be (batch_size, memory_size)

        padded_sorted_usage = torch.cat([one, sorted_usage], dim=1)
        # Now we can take the "exclusive" cumprod of the `sorted_usage` by taking
        # the cumprod of `padded_sorted_usage` and dropping the last column.
        cumprod_sorted_usage = padded_sorted_usage.cumprod(dim=1)[:, :-1]

        # Next we find the allocation weights.
        sorted_allocation = (1 - sorted_usage) * cumprod_sorted_usage
        # And unsort them using the original indices in `phi`.
        allocation_weights = sorted_allocation.gather(dim=1, index=phi)

        return allocation_weights


    def update_memory_data(self, weights, erases, writes):
        weights = weights.to(self.device)
        erases = erases.to(self.device)
        writes = writes.to(self.device)
        """
        Update the data of the memory. Returns the updated memory.
        The equation in the paper is I believe equivalent to this:
              memory_data * erase_factor   +   write_words
        M_t = M_t-1 o (1 - w_t^T * e_t) + (w_t^T * v_t)

        Though, I don't think that is how the "erased memory" is calculated in the
        source code. It doesn't do matrix multiplication. Instead, it computes the
        outer product of the weights and the erase vectors for each write head,
        and then it takes the product of (1 - result) through all write heads.
        """

        # Take the outer product of the weights and erase vectors per write head.
        weighted_erase = weights.unsqueeze(dim=-1) * erases.unsqueeze(dim=-2)
        # Take the aggregate erase factor through all write heads.
        erase_factor = torch.prod(1 - weighted_erase, dim=1)

        # Calculate the weighted words to add/write to memory.
        write_words = weights.transpose(1, 2) @ writes

        # Return the updated memory
        return self.memory_data * erase_factor + write_words


    def update_linkage(self, write_weights):
        write_weights = write_weights.to(self.device)
        """
        Updates the temporal linkage.
        Returns a tuple (link, precedence_weights)

        We expand the write weights to form a matrix such that

              [w_1, w_1, w_1]         [w_1, w_2, w_3]
        w_i = [w_2, w_2, w_2],  w_j = [w_1, w_2, w_3]
              [w_3, w_3, w_3]         [w_1, w_2, w_3]

        for each write head, i.e. dim(w_i) = dim(w_j) =
        (self.batch_size, num_writes, memory_size, memory_size),
        where in the above example, memory_size = 3.
        This way, it can be shown that element-wise multiplication with
        the link matrix such as (1 - w_i - w_j) * L
        satisfies L[i,j] = (1 - w[i] - w[j]) @ L_prev[i,j].
        We can arrive to the same conclusion using the same logic for w[i] * p[j].
        (I'm explaining this because it slightly confused me when I first saw it).
        """
        w_i = write_weights.unsqueeze(dim=-1)
        w_j = write_weights.unsqueeze(dim=-2)
        p_j = self.precedence_weights.unsqueeze(dim=-2)  # p{t-1}_j to be pedantic
        link = (1 - w_i - w_j) * self.link + w_i * p_j
        inverted_eye = 1 - torch.eye(self.memory_size, device=self.device).expand_as(link)
        link = link * inverted_eye  # Set diagonal to 0s

        # Calculate precedence weightings
        precedence_weights = write_weights + self.precedence_weights * (
            1 - write_weights.sum(dim=2, keepdim=True))

        return link, precedence_weights


    def update_read_weights(self, link, read_modes, content_weights):
        link = link.to(self.device)
        read_modes = read_modes.to(self.device)
        content_weights = content_weights.to(self.device)
        """
        Update read weights.
        `content_weights` (self.batch_size, num_reads, memory_size)
        """
        
        # Calculate the directional read weights
        # both dim: (self.batch_size, num_reads, num_writes, memory_size)
        backward_weights = self.directional_read_weights(link, forward=False)
        forward_weights = self.directional_read_weights(link, forward=True)

        # These are the (chosen) ranges of the three modes by definition
        backward_mode_range = range(self.num_writes)
        forward_mode_range  = range(self.num_writes, 2 * self.num_writes)
        content_mode_range  = range(2 * self.num_writes, 2 * self.num_writes + 1)

        # Extract the tensors for each mode (note their dimensions)
        # forward/backward dim: (self.batch_size, num_reads, num_writes, 1)
        # content dim: (self.batch_size, num_reads, 1)
        backward_mode = read_modes[..., backward_mode_range].unsqueeze(dim=-1)
        forward_mode  = read_modes[..., forward_mode_range].unsqueeze(dim=-1)
        content_mode  = read_modes[..., content_mode_range]

        # Get the final read weightings depending on the focus of the current
        # mode using the modes weights to interpolate among the three read weights.
        # (We sum the weights across the write heads for backward/forward modes).
        #backward_read = torch.sum(backward_weights * forward_mode, dim=2)
        backward_read = torch.sum(backward_weights * backward_mode, dim=2)
        forward_read = torch.sum(forward_weights * forward_mode, dim=2)
        content_read = content_mode * content_weights

        return backward_read + forward_read + content_read


    def directional_read_weights(self, link, forward):
        link = link.to(self.device)
        

        # Transpose link in case it is forward weightings (note opposite case)
        if forward: link = link.transpose(2, 3)

        # Add a dim for write heads and multiply with the link matrix.
        # Notice that dim 1 will be expanded to `num_writes` automatically.
        dir_weights = self.read_weights.unsqueeze(dim=1) @ link

        # Return the directional weights with the flip fix as suggested.
        return dir_weights.transpose(1, 2)

    def get_memory_state(self):
        """
        Returns the current state of the memory, including the memory content,
        read weights, write weights, and other relevant states.
        """
        return {
            'memory_data': self.memory_data,
            'read_weights': self.read_weights,
            'write_weights': self.write_weights,
            'precedence_weights': self.precedence_weights,
            'link': self.link,
            'usage': self.usage
        }
    
    def set_memory_state(self, memory_state):
        """
        Restores the state of the memory from the given memory_state.
        """
        self.memory_data = memory_state['memory_data']
        self.read_weights = memory_state['read_weights']
        self.write_weights = memory_state['write_weights']
        self.precedence_weights = memory_state['precedence_weights']
        self.link = memory_state['link']
        self.usage = memory_state['usage']

