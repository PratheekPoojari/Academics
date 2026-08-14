# Digital Image Processing(D.I.P)

- `ArithematicOperations.py` — Takes two images as input, and then performs arithematic operations such as Addition, Subtraction and Mean Calculation using OpenCV's
                               'cv2.add()', 'cv2.subtract()', 'cv2.mean()' functions. Displays the images and the results of addition and subtraction.
- `DCT.py` — Applies Discrete Cosine Transform to an image, converting it to frequency domain image. Then reconstructs the image, and displays all 3 images
             ('Original Image', 'DCT frequency image' and 'Reconstructed image').
- `DFT.py` — Applies Discrete Fourier Transform to an image, converting it to frequency domain image, and then uses FFT to show the difference in the frequecy domain
             image, with and without FFT. Displays all three images.
- `Grayscale.py` — Reads an image(college logo, .jpg format), renders it to the screen in color and grayscale.
- `LogTransformation.py` — Applies the Log Transformation to the given image. 
- `NegativeTransformation.py` —  Gives us the 'Negative' of the input image.
- `Power_Law_Transformation.py` — Applies Power Law Transformation to the image.
- `SamplingQuantization` — Reads an image, renders the image, it's downsized version(by 50%), grayscale version, quantized version,
                           and then the original, resized and quantized all side by side.

# Machine Learning(M.L)

- `AdaBoostClassifier.py` — Demonstrates AdaBoost using decision tree algorithm.
- `BaggingClassifier.py` — Demonstartes Bagging using decision tree algorithm.
- `GA_Operators_BinaryData.py` — Demonstrate Selection, CrossOver, and Mutation operations using simple 'BINARY BITS'.
- `GA_RouteOptimization.py` — Demonstrate Selection, CrossOver, and Mutation operations using simple Route Optimization Delivery Robot.
- `GaussianMixtureModel.py` — Displays the graph of 3 clusters('Before using GMM', 'Initial Random assignment' and 'After using GMM').
- `RandomForestClassifier.py` — Demonstrates the working of Random Forest Algorithm.
- `VotingClassifier.py` — Demonstrates the best model among Decision Tree, KNN and Naive Baiyes for Hard Voting.
- `Distance Measures` — Implemented KNN to find distance using 'Euclidean distance measure' and 'Manhattan distance measure'.
- `Reinforcement Learning` — Simulates an agent, learning through reward and penalty system. Robot vaccum cleaner used as an example
- `Q Learning` — Demonstrates the use of Q learning in finding the optimal path in a 'Grid Environment'.
- `Single Layer Perceptron` — Demonstrates the Use of a Single Layer Perceptron 
- `Multi Layer Perceptron` — Demonstrates the use of Multi Layer Perceptron and 'Scaling' to achieve optimal results.

# Natural Language Processing(N.L.P)

- `program1.py` — Sentence, Word, and Character Tokenizing(nltk librarie's 'tokenize' module(sent_tokenize, word_tokenize) used for Sentence and Word,). 
                  'list' function used for character;
                  Cleaned data using 'String' librarie's '.punctuation' module(string.punctuatuion), removed stopwords using nltk librarie's 'corpus' module
                  (set(stopword.words())).
                  Stemmed and Lemmatized using nltk librarie's 'PorterStemmer' and 'WordNetLemmatizer' modules(PorterStemmer(), WordNetLemmatizer, .join(lemmatized)).
                  Final outcome printed on the Screen.

- `program2.py` — Read a '.docx' file and stored the contents in 'text' variable. Tokenized into 'sentences' and 'words'. Converted the entire file into 'lowercase'.
                  Cleaned the text of any punctuations, and printed output the first 50 words. Filtered the set stopwords and output the first 50 filtered words.
