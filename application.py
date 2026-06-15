from flask import Flask,jsonify,render_template,request
import pandas as pd
import numpy as np
import pickle
import seaborn as sns 
from sklearn.preprocessing import StandardScaler

application=Flask(__name__)
app=application
ridge_model=pickle.load(open('models/ridge.pkl','rb'))
scaler_model=pickle.load(open('models/scaler.pkl','rb'))

@app.route('/')
def home():
    return render_template('home.html')


@app.route('/predict',methods=['GET','POST'])
def predict_page():
    if request.method=='POST':
        Temprature=float(request.form.get('Temperature'))
        RH=float(request.form.get('RH'))
        WS=float(request.form.get('Ws'))
        Rain=float(request.form.get('Rain'))
        FFMC=float(request.form.get('FFMC'))
        DMC=float(request.form.get('DMC'))
        ISI=float(request.form.get('ISI'))
        CLASSES=float(request.form.get('Classes'))
        Region=float(request.form.get('Region'))
        
        new_scaled_data=scaler_model.transform([[Temprature,RH,WS,Rain,FFMC,DMC,ISI,CLASSES,Region]])
        results=ridge_model.predict(new_scaled_data)
        return render_template('predict_page.html',results=round(results[0],3))
    else :
        return render_template('predict_page.html')

if __name__ =='__main__':
    app.run(host='0.0.0.0',debug=True)