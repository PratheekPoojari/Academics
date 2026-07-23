import nltk
import string

# Sentence Tokenize
from nltk.tokenize import sent_tokenize

text = """The C Programming Language (sometimes termed K&R, after its authors initials) is a computer programming book written by Brian Kernighan
        and Dennis Ritchie, the latter of whom originally designed and implemented the C programming language,
        as well as co-designed the Unix operating system with which development of the language was closely intertwined.
        The book was central to the development and popularization of C and is still widely read and used.
        Because the book was co-authored by the original language designer, and because the first edition of the book served 
        for many years as the de facto standard for the language,the book was regarded by many to be the authoritative reference on C."""

sentence = sent_tokenize(text)
print(sentence)

print()

# Word Tokenize
from nltk.tokenize import word_tokenize

text1 = "The National Flag of India is Called Tiranga"

word = word_tokenize(text1)
print(word)

print()

# Character Tokenize

text2 = "The National Flag"

characters = list(text2)
print(characters)

print()

# Clean Data
text3 = "Hello!! The National Flag is called Tiranga."
sent1 = sent_tokenize(text3)
word1 = word_tokenize(text3)

clean_words = [word for word in word1 if word not in string.punctuation ]
clean_sent = [word for word in word1 if word not in string.punctuation]
clean_sent = " ".join(clean_words)

print(clean_words)
print(clean_sent)

print()

# Remove Stopwords
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))

text4 = "Hello!! the National Flag of India is called Tiranga."

word2 = word_tokenize(text4)

filtered = [word for word in word2 if word.lower() not in stop_words]

print(filtered)

print()

# Stemming

from nltk.stem import PorterStemmer, WordNetLemmatizer
stemmer = PorterStemmer()
stemmed = [stemmer.stem(word) for word in clean_words]

# Lemmatization
lemmatizer = WordNetLemmatizer()
lemmatized = [lemmatizer.lemmatize(word) for word in clean_words]

print()

# Final Outcome
print("Final Processed Text:")
print(" ".join(lemmatized))
