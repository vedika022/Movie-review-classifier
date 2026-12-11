from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk import download

porter = PorterStemmer()

def tokenizer(text) :
    return text.split()


def tokenizer_porter(text) :
    porter = PorterStemmer()
    return [porter.stem(word) for word in text.split()]


# try:
#     stop = stopwords.words("english")
# except LookupError:
#     download("stopwords", quiet=True)
#     stop = stopwords.words("english")

# stemmed_stop = [porter.stem(word) for word in stop]