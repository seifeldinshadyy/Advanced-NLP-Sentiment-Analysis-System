# Advanced NLP & Sentiment Analysis System

An educational NLP project covering the complete text-processing
pipeline, from web/data collection and preprocessing to classical
feature extraction, word embeddings, deep-learning-based sentiment
classification, and recurrent neural network text generation.

## Overview

This project explores several Natural Language Processing techniques and
compares different approaches for working with unstructured text.

The project includes:

-   Text collection and web scraping
-   Text cleaning and preprocessing
-   Tokenization and stop-word removal
-   TF-IDF implementation from scratch
-   FastText-based text preprocessing workflow
-   CNN-based sentiment classification
-   Character-level RNN text generation
-   Word-level RNN text generation
-   Model evaluation using validation and loss measurements

## Project Workflow

``` text
Raw Text / Web Data
        │
        ▼
Data Collection
        │
        ▼
Text Preprocessing
        │
        ├── Lowercasing
        ├── Punctuation Removal
        ├── Tokenization
        └── Stop-word Removal
        │
        ▼
Feature Representation
        │
        ├── TF-IDF
        ├── FastText Embeddings
        └── One-Hot Encoding
        │
        ├───────────────────────┐
        ▼                       ▼
CNN Sentiment Analysis     RNN Text Generation
                                │
                         ├── Character RNN
                         └── Word RNN
```

## Main Components

### 1. Text Preprocessing

The preprocessing notebooks demonstrate how raw text can be transformed
into a representation suitable for NLP models.

The workflow includes:

-   Converting text to lowercase
-   Removing punctuation and unwanted characters
-   Normalizing whitespace
-   Tokenizing text
-   Removing English stop words
-   Converting cleaned text into structured datasets

The project also includes examples of collecting and processing text
from web pages using `BeautifulSoup`.

### 2. TF-IDF From Scratch

The project includes a custom `TF_IDF` implementation rather than
relying entirely on a library implementation.

The implementation:

-   Builds a vocabulary from documents
-   Calculates inverse document frequency (IDF)
-   Calculates term frequency (TF)
-   Produces TF-IDF vectors
-   Applies vector normalization
-   Identifies high-scoring terms

The implementation uses:

``` text
TF-IDF = TF × IDF
```

with smoothed IDF:

``` text
IDF = log((1 + N) / (1 + document_frequency)) + 1
```

This component was designed to demonstrate the underlying mechanics of
TF-IDF.

### 3. FastText Data Pipeline

The FastText notebook works with Yelp review-tip text data.

The pipeline:

1.  Loads text records from `yelp_academic_dataset_tip.json`
2.  Extracts the review text
3.  Cleans punctuation and whitespace
4.  Converts text to lowercase
5.  Saves the processed text for downstream NLP tasks

### 4. CNN Sentiment Classification

A CNN model is used for three-class sentiment classification.

The workflow includes:

-   Text tokenization
-   Sequence conversion
-   Padding
-   Sentence representation using 100-dimensional vectors
-   Multiple `Conv1D` branches
-   Global max pooling
-   Feature concatenation
-   Dense classification layer
-   Dropout regularization
-   Softmax output

The CNN experiments compare different convolution kernel-size
configurations:

``` text
(2, 3, 4)
(3, 4, 5)
(4, 5, 6)
```

Each configuration is evaluated using **5-fold stratified
cross-validation**.

The model uses:

-   64 convolution filters per branch
-   ReLU activation
-   Global Max Pooling
-   64-unit dense layer
-   Dropout = 0.5
-   3-class softmax output
-   Adam optimizer
-   Categorical cross-entropy loss

### 5. Character-Level RNN

A custom character-level RNN is implemented using NumPy.

The model includes:

-   One-hot character encoding
-   Hidden-state recurrence
-   `tanh` activation
-   Softmax output
-   Cross-entropy loss
-   Forward propagation
-   Backpropagation through time
-   Text generation with temperature control

The implementation is intentionally built at a low level to demonstrate
how a recurrent neural network processes sequential text.

A toy corpus is used to train the model and generate new text from a
starting sequence.

### 6. Word-Level RNN

The project also implements a custom word-level RNN.

The model supports:

-   Word-level vocabulary creation
-   One-hot word representation
-   Word embeddings
-   Recurrent hidden states
-   `tanh` activation
-   Softmax output
-   Cross-entropy loss
-   Backpropagation through time
-   Word-level text generation

The model uses a configurable embedding size and hidden-layer size.

## Technologies

### Programming

-   Python
-   NumPy
-   Pandas

### NLP

-   NLTK
-   TF-IDF
-   FastText
-   Tokenization
-   Text preprocessing
-   Stop-word removal

### Machine Learning / Deep Learning

-   TensorFlow
-   Keras
-   Scikit-learn
-   CNN
-   RNN
-   Word embeddings
-   Cross-validation

### Data Collection

-   Requests
-   BeautifulSoup
-   Wikipedia API

## Repository Structure

``` text
.
├── cnn_sentiment_analysis.ipynb
├── fasttext.ipynb
├── preprocessing.ipynb
├── rnn_text_generation.ipynb
├── tf_idf.ipynb
├── Datasets/
│   └── sentiment_analysis.csv
└── README.md
```

> Dataset filenames and paths may need to be adjusted depending on the
> local project structure.

## Installation

Clone the repository:

``` bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_PROJECT_FOLDER>
```

Create a virtual environment:

``` bash
python -m venv venv
```

Activate it on Windows:

``` bash
venv\Scripts\activate
```

Install the main dependencies:

``` bash
pip install numpy pandas nltk scikit-learn tensorflow requests beautifulsoup4 wikipedia-api
```

Download the required NLTK resources:

``` python
import nltk

nltk.download("punkt")
nltk.download("stopwords")
```

## Running the Notebooks

Start Jupyter:

``` bash
jupyter notebook
```

Recommended order:

1.  `preprocessing.ipynb`
2.  `tf_idf.ipynb`
3.  `fasttext.ipynb`
4.  `cnn_sentiment_analysis.ipynb`
5.  `rnn_text_generation.ipynb`

## Evaluation

### CNN Sentiment Analysis

The CNN sentiment classifier uses **5-fold stratified cross-validation**
to compare different convolution kernel configurations.

The current notebook records an average validation accuracy of
approximately **39.88%** for each tested kernel-size configuration.

Because this result is relatively low, it should be treated as an
experimental benchmark rather than a claim of production-level sentiment
classification performance.

### Character RNN

The character-level RNN demonstrates successful loss reduction during
training. In the provided toy-corpus experiment, the reported loss
decreases substantially during training, demonstrating that the custom
recurrent model learns the sequential structure of the training text.

### Word RNN

The word-level RNN is trained using custom embeddings, recurrent hidden
states, softmax output, and cross-entropy loss. The notebook records the
training loss across multiple training stages and uses the trained model
to generate sequences of words.

## Key Learning Outcomes

This project demonstrates practical understanding of:

-   NLP preprocessing pipelines
-   TF-IDF mathematics and implementation
-   Word embeddings
-   Text classification
-   CNNs for NLP
-   RNNs for sequence modeling
-   One-hot encoding
-   Softmax and cross-entropy
-   Backpropagation through time
-   Cross-validation
-   Data collection and web scraping
-   Model experimentation and evaluation

## Limitations

This repository is primarily an educational and experimental NLP
project.

-   The sentiment classification experiment has limited performance in
    its current configuration.
-   The RNN text-generation experiments use relatively small corpora.
-   The notebooks are designed for experimentation rather than
    production deployment.
-   Dataset paths may require local configuration.
-   Some data-collection notebooks depend on external websites or APIs
    and may require changes if those sources change.

## Future Improvements

Possible improvements include:

-   Fine-tuning pretrained Transformer models such as BERT
-   Improving sentiment-data quality and class balance
-   Hyperparameter optimization for the CNN
-   Using pretrained FastText vectors directly for model initialization
-   Adding LSTM/GRU architectures
-   Implementing attention mechanisms
-   Expanding the text-generation corpus
-   Adding automated experiment tracking
-   Building a unified training and evaluation pipeline

## Author

**Seif Eldin Shady Abdelsalam**

Computer Science / Artificial Intelligence Student\
Cairo University

------------------------------------------------------------------------

## Project Focus

**NLP • Machine Learning • Deep Learning • Sentiment Analysis • Text
Classification • Text Generation • Word Embeddings • RNN • CNN •
TF-IDF**
