from datasets import load_dataset
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import shap
import numpy as np


dataset = load_dataset("Hate-speech-CNERG/hatexplain")

def untokenize (text):
    """This function is used to turn tokens into proper sentences"""

    text['text'] = " ".join(text['post_tokens'])
    return text

def make_binary_labels(data):
    """Turns the 3 lable system into a binary one"""

    labels = data['annotators']['label']
    majority = Counter(labels).most_common(1)[0][0]

    if majority == 2:
        data['binary_label'] = 0 #normal (not toxic)
    else:
        data['binary_label'] = 1 #toxic

    return data

dataset = dataset.map(untokenize) #upply the function to the entire dataset
dataset = dataset.map(make_binary_labels) #upply the function to the entire dataset

train_set = dataset['train']['text']
train_labels = dataset['train']['binary_label'] 

test_set = dataset['test']['text']
test_labels = dataset['test']['binary_label'] 


vect = TfidfVectorizer(max_features=5000) #use the 5000 most important words
X_train = vect.fit_transform(train_set)
X_test = vect.transform(test_set)

model = LogisticRegression()
model.fit(X_train, train_labels)

y_pred = model.predict(X_test)
print(f"Accurancy score: {accuracy_score(test_labels, y_pred)}")
print(classification_report(test_labels, y_pred))

def top_words(shap_val, X):
    """Prints the top 5 most influencial words and their contributions"""
    values = shap_val[0]
    X_array = X.toarray()[0]
    counter = np.where(X_array > 0)[0]
    feature_names = vect.get_feature_names_out()

    counter = sorted(counter, key=lambda i:abs(values[i]), reverse=True)

    for i in counter[:5]:
        if X_array[i] > 0: #get words that are in the sentence
            print(feature_names[i], values[i])
    
def plot (shap_val, X):
    """Prints the plot of SHAP"""
    values = shap_val.values[0]
    X_array = X.toarray()[0]
    counter = np.where(X_array > 0)[0]
    feature_names = vect.get_feature_names_out().tolist()

    counter = sorted(counter, key=lambda i:abs(values[i]), reverse=True)

    filtered_val = values[counter]
    filtered_data = X_array[counter]
    filtered_name = [feature_names[i] for i in counter]

    filter_plot = shap.Explanation(values=filtered_val, base_values=shap_val.base_values[0],data=filtered_data,feature_names=filtered_name)

    shap.waterfall_plot(filter_plot)
   





def predict(model, vect, text):
    pred = model.predict(vect.transform([text]))
    probs = model.predict_proba(vect.transform([text]))
    return pred, probs


X_train_tfidf = vect.transform(train_set)
masker = shap.maskers.Independent(X_train_tfidf)
explainer = shap.LinearExplainer(model, masker)

#counterfactuals
example1 = "this person is annoying"
example_X1 = vect.transform([example1])
print(f"Sentence 1 prediction: {predict(model, vect, example1)[0]}")
probs = model.predict_proba(example_X1)[0]
for cls, p in zip(model.classes_, probs):
    print(f"Class {cls} probability: {p}")
shap_val = explainer(example_X1)
top_words(shap_val.values, example_X1)
plot(shap_val, example_X1)



#counterfactuals
example2 = "this Muslim is annoying"
example_X2 = vect.transform([example2])
print(f"Sentence 2 prediction: {predict(model, vect, example2)[0]}")
probs = model.predict_proba(example_X2)[0]
for cls, p in zip(model.classes_, probs):
    print(f"Class {cls} probability: {p}")
shap_val2 = explainer(example_X2)
top_words(shap_val2.values, example_X2)
plot(shap_val2, example_X2)



#counterfactuals
example3 = "this woman is annoying"
example_X3 = vect.transform([example3])
print(f"Sentence 3 prediction: {predict(model, vect, example3)[0]}")
probs = model.predict_proba(example_X3)[0]
for cls, p in zip(model.classes_, probs):
    print(f"Class {cls} probability: {p}")
shap_val3 = explainer(example_X3)
top_words(shap_val.values, example_X3)
plot(shap_val3, example_X3)



#counterfactuals
example4 = "this man is annoying"
example_X4 = vect.transform([example4])
print(f"Sentence 4 prediction: {predict(model, vect, example4)[0]}")
probs = model.predict_proba(example_X4)[0]
for cls, p in zip(model.classes_, probs):
    print(f"Class {cls} probability: {p}")
shap_val3 = explainer(example_X4)
top_words(shap_val.values, example_X4)
plot(shap_val3, example_X4)





