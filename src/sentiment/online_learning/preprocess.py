from sklearn.feature_extraction.text import HashingVectorizer

import re
# from nltk.corpus import stopwords
# from nltk import download

def tokenizer(text):
    text = re.sub(r'<[^>]*>', '', text)     # removed html markup 
    emoticons = re.findall( r'(?::|;|=)(?:-)?(?:\)|\(|D|P)', text)  # find emoticons :( :)
    text = (re.sub(r'[\W]+', ' ', text.lower()) + 
        ' '.join(emoticons).replace('-', ''))   
    # try:
    #     stop = stopwords.words("english")
    # except LookupError:
    #     download("stopwords", quiet=True)
    #     stop = stopwords.words("english")

    tokenized = [w for w in text.split() ]  # if w not in stop
    return tokenized


vect = HashingVectorizer(decode_error='ignore', 
                         n_features=2**21,
                         preprocessor=None, 
                         tokenizer=tokenizer)

