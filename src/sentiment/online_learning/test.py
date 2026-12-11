from sentiment.online_learning.preprocess import vect 
from sentiment.online_learning.data import get_minibatch
  

def evaluate(clf,doc_stream):
    X_test, y_test = get_minibatch(doc_stream, size=5000)
    X_test = vect.transform(X_test)

    return print('Accuracy: %.3f' % clf.score(X_test, y_test))