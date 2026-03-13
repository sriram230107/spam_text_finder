import pandas as pd 
import string
from sklearn.feature_extraction.text import TfidfVectorizer as txt
from sklearn.metrics import confusion_matrix,accuracy_score
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import joblib as jb

data=pd.read_csv("spam.csv",encoding=("latin-1"))
data=data[["v1","v2"]]
data.columns=['label','message']

def cleantxt(text):
    text=text.lower()
    text="".join(char for char in text if char not in string.punctuation)
    return text
data["cleandat"]=data["message"].apply(cleantxt)
vec=txt()
x=vec.fit_transform(data["cleandat"])
y=data["label"]
print(x.shape)
xtr,xte,ytr,yte=train_test_split(x,y,test_size=0.2,random_state=42)
model=SVC(kernel="linear")
model.fit(xtr,ytr)
pred=model.predict(xte)
print("accuracy score : ",accuracy_score(yte,pred))
print("confusion matrix : ",confusion_matrix(yte,pred))
jb.dump(model,"smdl.pkl")
jb.dump(vec,"vmdl.pkl")
