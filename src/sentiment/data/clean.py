import re
import pandas as pd

def preprocessor(text):

    text = re.sub(r'<[^>]*>', '', text)     # removed html markup 
    emoticons = re.findall( r'(?::|;|=)(?:-)?(?:\)|\(|D|P)', text)  # find emoticons :( :)
    text = (re.sub(r'[\W]+', ' ', text.lower()) + 
        ' '.join(emoticons).replace('-', ''))       
    # remove all non word charecters, convert to lowercase, add the emoticons at the end without nose :-(
    
    return text

# print(preprocessor("</a>This :) is :( a test :-)!"))

df = pd.read_csv('data\\interim\\movie_data.csv')

# print("Last 50 chars of the first doc : ",df.loc[0, 'review'][-50:])
# print("After preprocessing ..: ", preprocessor(df.loc[0, 'review'][-50:]))

df['review'] = df['review'].apply(preprocessor)

df.to_csv('data\\cleaned\\movie_data_cleaned.csv', encoding='utf-8')