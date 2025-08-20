import concurrent.futures
import requests
import os
import pandas as pd
import gzip
import nltk
from urllib.parse import urljoin
import pyarrow.parquet as pq
from io import BytesIO
import logging
from config import get_config
from langdetect import detect  # Import the detect function from langdetect

logging.basicConfig(level=logging.DEBUG)

nltk.download('punkt')



def get_wet_files_list(index_url, local_index_path):
    """ Fetch and save the list of WET file paths from a Common Crawl index, handling gzip compression and using local cache. """
    # Check if the local index file already exists
    if os.path.exists(local_index_path):
        logging.info(f"Using cached index file: {local_index_path}")
        with open(local_index_path, 'rt', encoding='utf-8') as file:
            wet_paths = file.read().strip().split('\n')
    else:
        try:
            logging.info(f"Downloading index file from: {index_url}")
            response = requests.get(index_url)
            response.raise_for_status()  # This will raise an HTTPError if the HTTP request returned an unsuccessful status code

            # Use BytesIO to handle the in-memory byte stream
            compressed_file = BytesIO(response.content)
            with gzip.open(compressed_file, 'rt', encoding='utf-8') as file:
                wet_paths = file.read().strip().split('\n')
            # Save the decompressed content to a local file for future use
            with open(local_index_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(wet_paths))
        except requests.exceptions.RequestException as e:
            logging.error(f"Failed to fetch the index from {index_url}: {e}")
            raise
        except gzip.BadGzipFile:
            logging.error(f"The file at {index_url} was not a valid gzip file.")
            raise
    return wet_paths

def download_wet_file(url, output_directory):
    """Download a WET file and save it locally."""
    local_filename = url.split('/')[-1]
    path = os.path.join(output_directory, local_filename)
    parquet_path = path.replace('.warc.wet.gz', '.parquet')

    # Check if the Parquet file already exists to avoid reprocessing
    if os.path.exists(parquet_path):
        print(f"Parquet file already exists: {parquet_path}")
        return None  # No need to download or process

    print("Downloading URL:", url)
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.36'}
    response = requests.get(url, headers=headers, stream=True)
    print("Response status:", response.status_code)
    if response.status_code == 200:
        with open(path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download completed:", path)
    else:
        print("Failed to download file, status code:", response.status_code)
    return path

def process_wet_file(filepath):
    """Process the downloaded WET file into single English sentences and save as a Parquet file."""
    if filepath is None:
        return  # Skip processing if the file was not downloaded or already processed
    parquet_path = filepath.replace('.warc.wet.gz', '.parquet')
    
    # Check if the Parquet file already exists
    if os.path.exists(parquet_path):
        print(f"Parquet file already exists: {parquet_path}")
        return parquet_path

    with gzip.open(filepath, 'rt', encoding='utf-8') as file:
        text_buffer = []
        collecting_text = False
        sentences = []
        for line in file:

            line = line.strip()
            if line == '':
                continue
            if line.startswith('WARC/1.0'):
                if collecting_text:
                    # Process the collected text
                    text = ' '.join(text_buffer)
                    # Tokenize into sentences
                    try:
                        doc_sentences = nltk.sent_tokenize(text)
                        for sentence in doc_sentences:
                            # Detect language
                            try:
                                lang = detect(sentence)
                                if lang == 'en':
                                    sentences.append(sentence)
                            except:
                                continue  # Skip sentences where language detection fails
                    except:
                        pass
                    text_buffer = []
                collecting_text = False
                continue
            if line.startswith('WARC-Type:') and 'conversion' in line:
                collecting_text = True
                continue
            if collecting_text:
                text_buffer.append(line)
        # Process any remaining text
        if text_buffer:
            text = ' '.join(text_buffer)
            try:
                doc_sentences = nltk.sent_tokenize(text)
                for sentence in doc_sentences:
                    try:
                        lang = detect(sentence)
                        if lang == 'en':
                            sentences.append(sentence)
                    except:
                        continue
            except:
                pass

    # Create DataFrame and save to Parquet
    if sentences:
        df = pd.DataFrame(sentences, columns=['sentence'])
        df.to_parquet(parquet_path, engine='pyarrow')
        print("Parquet file saved:", parquet_path)
    else:
        print("No English sentences found in:", filepath)
    os.remove(filepath)
    print("Original file removed:", filepath)
    return parquet_path

def download_and_process(url, output_directory):
    """Download and process the WET file in one step."""
    local_path = download_wet_file(url, output_directory)
    parquet_file = process_wet_file(local_path)
    print(f"Processed and stored {parquet_file}")

def main():
    #index_url = 'https://commoncrawl.s3.amazonaws.com/crawl-data/CC-MAIN-2023-18/wet.paths.gz'
    index_url = 'https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-18/wet.paths.gz'
    base_url = 'https://data.commoncrawl.org/'
    output_directory = get_config()['output_directory']
    local_index_path = os.path.join(output_directory, 'wet.paths')

    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    wet_file_paths = get_wet_files_list(index_url, local_index_path)
    print("Indexes acquired")  # , wet_file_paths)

    # Process in parallel
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            # Adjust max_workers based on your CPU/core count (e.g., 4 or more)
            futures = [executor.submit(download_and_process, urljoin(base_url, path.strip()), output_directory) 
                    for path in wet_file_paths[:10]]  # Adjust the number of files to process

            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    if result is not None:
                        # Process completed successfully
                        print(f"Successfully processed and stored Parquet file: {result}")
                    else:
                        # File was skipped, add more detail on why it was skipped
                        print("File processing skipped: Parquet file already exists or no file to process.")
                except Exception as e:
                    # Log detailed error information
                    print(f"An error occurred while processing the file: {e}")

    except KeyboardInterrupt:
            print("Program interrupted by user. Exiting gracefully...")
    
if __name__ == "__main__":
    main()
