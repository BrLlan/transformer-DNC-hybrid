README.md

This project was done for a master thesis which was submitted in January. It encompasses an attempt to merge the Transformer architecture with a latent memory component to allow for greater memory recall.

Additionally, the memory component was equipped with a looping ability to allow the system to reason over it's memories several times before producing an output.

Three different hybrids were created.

Variant 1 - Encoder, DNC, Decoder (EDD) In this variant the DNC is integrated af-ter the encoder’s output, giving it full access to the embeddings for storing and process-
ing them. The encoder processes the input sequence, generating contextualized token
embeddings (shape: batch × sequence length × embedding size). The
encoder’s output is then flattened, treating the entire sequence as a single input to the
DNC. This design reduces the computational burden compared to token-by-token pro-
cessing. The DNC runs iteratively over the input, retaining its memory across iterations,
allowing for “reflection” on past and current data which enables reflective reasoning.
The DNC output was then passed to the Decoder, acting as the new “embeddings”.

Variant 2 - Decoder only plus DNC (DD): Initially, the DNC was added after the
Decoder-only part, analogous to the first modification. This proved problematic:
During training, the Decoder predicts a full sentence but uses an attention mask to
artificially block a token from "looking ahead" by referencing tokens that would come
in the future. Thus, it predicts one full sentence at once, drastically reducing compute
time.
During inference, one token is predicted at a time, with each new token added to the
Decoder’s previous input to slowly form a full sentence.
With the DNC component added, the system could not be modified to produce only
one token, as a transformer can during evaluation, since the projection layer comes
before the DNC.
Instead, a deeper modification was implemented: rather than merely concatenating
the Decoder and DNC, the DNC was directly included in the Decoder modules. A
special Decoder block was created that replaced the penultimate step (the feedforward
network) with the DNC in question. This has functionally the same effect as chaining
the Decoder and DNC together but adds the DNC before the projection layer, allowing
inference to work as intended.
(Side note: Technically, training the system to output full sentences should have
been entirely possible. However, during training with teacher forcing, the full sequence
length was occupied by the input, leaving no room for previous tokens and no output
could be generated correctly. Attempts to replace part of the input with the last gener-
ated token failed to produce useful results.)

Variant 3 - DNC in the Self Attention Component, Mnemonic Attention (MA)
Originally, it was planned to replace the DNC’s LSTM control system with the trans-
former self-attention. This would have meant that any attention operation could only
have been run over data retrieved in the previous timestep. This defeats the idea of
having memory available during the processing of new input.
Instead, the DNC wasn’t merely chained with transformer components. Instead,
the DNC output was incorporated into the transformer’s attention mechanism directly.
Specifically, the DNC’s cell state (the "short-term memory") was added to the atten-
tion matrices. One third of the cell state was added to each matrix Q,K and V of the
Transformer (this necessitates the cell state size to always be of size 3 * x * embedding
size).
In the other prototypes, the transformer outputs were processed by the DNC compo-
nent. In this variant, the transformer’s self-attention mechanism worked over a subsec-
tion of the DNC memory, allowing the system to dynamically attend to certain memory
aspects in relation to the input.
This allows the transformer part to calculate attention, meaning relevance, over the
input and a representation of the memory state simultaneously.
Originally, the DNC component was built into every attention module in every
block, with a memory update happening in each block as well. This added too much
computational overhead, making realistic training times impossible.
Instead, in this variant, while each self-attention call attends to the DNC’s cell state,
the DNC memory is only updated at the end of the Encoder and Decoder stacks, analo-
gous to the other two systems. This reduced computation sufficiently while still allowing
the system to converge.

This variant uses the orignal DNC architecture, using an LSTM as a controller. It is very large and requires several dozen GB of vram with it's current hyperparameter configuration.


To run it, copy the code to a local repository and make sure you have the packages listed in the requirements.txt.

It is recommended to use a python virtual environment for this.

To run use:
python3 solo_validation_memory_script.py  && python3 solo_validation_dnc_script.py && python3 solo_validation_decoder_dnc_script.py  

This will create a folder "mlrun" (unless it exists already)

Warning: if runs terminate prematurely, the data is sometimes not readable by MLFLow.

To see the results in MLFlow, follow the official steps:

To access the logs generated by MLflow, you need to follow these steps:

1. Start the MLflow Tracking Server:
   - Open a terminal or command prompt.
   - Navigate to the directory where your MLflow runs are stored. By default, this is in the `mlruns` directory in your current working directory.
   - Start the MLflow UI by running the command: `mlflow ui`
   - This will start a local server, typically accessible at `http://127.0.0.1:5000`.

2. Access the MLflow UI:
   - Open a web browser.
   - Go to `http://127.0.0.1:5000`.
   - You will see the MLflow tracking UI, which lists all your experiments and runs.

3. Navigate to Your Experiment:
   - Find the experiment under which your run was logged. This is typically named after the directory where your code is executed.
   - Click on the experiment name to see a list of all runs associated with that experiment.

4. View the Run Details:
   - Click on a specific run to view detailed logs and metrics.
   - You can see all the parameters, metrics, and artifacts (like model files) logged for that run.
   - Look for the memory usage metrics you logged (`train_memory_allocated_gb`, `train_memory_reserved_gb`, etc.) under the metrics tab for each run.

By following these steps, you can access and analyze the memory usage logs and other metrics logged during your training process. This will help you understand the resource utilization and make necessary adjustments to optimize your model and training pipeline.


Examples of questions and answers will be in 
memory_source_expected_predicted.txt

and basic validation metrics will be here:
validation_metrics.txt


Following notes: the various models are currently set to use Opus_books as a dataset for training, a small hugging face dataset. This is a dummy load. The real training is supposed to happen on the CommonCrawl dataset, filtered for english.

The hyperparameters currently given in config.py are meant for a single, large scale GPU: NVIDIA H100 PCIe. 

The one used for training is currently down due to damage to the cooling systems. The current code was only tested with vastly reduced hyperparameters on a small, local machine.