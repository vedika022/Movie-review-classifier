import pyprind
import pandas as pd
import os
import numpy as np

# change the `basepath` to the directory of the
# unzipped movie dataset

basepath = 'data\\raw\\aclImdb'

labels = {'pos': 1, 'neg': 0}
pbar = pyprind.ProgBar(50000)
data = []

for s in ('test', 'train'):
    for l in ('pos', 'neg'):
        path = os.path.join(basepath, s, l)
        for file in os.listdir(path):
            with open(os.path.join(path, file), 
                      'r', encoding='utf-8') as infile:
                txt = infile.read()
            data.append([txt, labels[l]])
            pbar.update()
df = pd.DataFrame(data, columns=['review', 'sentiment'])

np.random.seed(0)     # ensure reproducability
df = df.reindex(np.random.permutation(df.index))    
# re-arranges indexes with a random permutation of current index

df.to_csv('data\\interim\\movie_data.csv', encoding='utf-8')
# print(df.head(3))
