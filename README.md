# Digital Image Processing(D.I.P)

- `program1.py` — Reads an image(college logo, .jpg format), renders it to the screen in color and grayscale.
- `program2.py` — Reads an image, renders the image, it's downsized version(by 50%), grayscale version, quantized version,
                  and then the original, resized and quantized all side by side.

# Machine Learning(M.L)

- `AdaBoostClassifier.py` — Demonstrates AdaBoost using decision tree algorithm.
- `BaggingClassifier.py` — Demonstartes Bagging using decision tree algorithm.
- `GaussianMixtureModel.py` — Displays the graph of 3 clusters('Before using GMM', 'Initial Random assignment' and 'After using GMM').
- `RandomForestClassifier.py` — Demonstrates the working of Random Forest Algorithm.
- `VotingClassifier.py` — Demonstrates the best model among Decision Tree, KNN and Naive Baiyes for Hard Voting.
- `Distance Measures` — Implemented KNN to find distance using 'Euclidean distance measure' and 'Manhattan distance measure'.
- `Reinforcement Learning` — Simulates an agent, learning through reward and penalty system. Robot vaccum cleaner used as an example
- `Q Learning` — Demonstrates the use of Q learning in finding the optimal path in a 'Grid Environment'.

# Natural Language Processing(N.L.P)

- `program1.py` — Sentence, Word, and Character Tokenizing(nltk librarie's 'tokenize' module(sent_tokenize, word_tokenize) used for Sentence and Word,). 
                  'list' function used for character;
                  Cleaned data using 'String' librarie's '.punctuation' module(string.punctuatuion), removed stopwords using nltk librarie's 'corpus' module
                  (set(stopword.words())).
                  Stemmed and Lemmatized using nltk librarie's 'PorterStemmer' and 'WordNetLemmatizer' modules(PorterStemmer(), WordNetLemmatizer, .join(lemmatized)).
                  Final outcome printed on the Screen.

- `program2.py` — Read a '.docx' file and stored the contents in 'text' variable. Tokenized into 'sentences' and 'words'. Converted the entire file into 'lowercase'.
                  Cleaned the text of any punctuations, and printed output the first 50 words. Filtered the set stopwords and output the first 50 filtered words.
