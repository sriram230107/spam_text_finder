import pandas as pd 
import numpy as np
import joblib as jb 


a=input("enter the text : ")

mod=jb.load("smdl.pkl")
vet=jb.load("vmdl.pkl")

av=vet.transform([a])

pred=mod.predict(av)

print("it is a :",pred[0])
