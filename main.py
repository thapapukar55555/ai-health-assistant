# # This is a sample Python script.
#
# # Press Shift+F10 to execute it or replace it with your code.
# # Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
#
#
# def print_hi(name):
#     # Use a breakpoint in the code line below to debug your script.
#     print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.
#
#
# # Press the green button in the gutter to run the script.
# if __name__ == '__main__':
#     print_hi('PyCharm')
#
# # See PyCharm help at https://www.jetbrains.com/help/pycharm/


from flask import Flask,request,render_template
import numpy as np
import pandas as pd
import pickle

##load databaases
# symptoms = pd.read_csv("datasets/symtoms_df.csv")
# diets = pd.read_csv("datasets/diets.csv")
# description = pd.read_csv("datasets/description.csv")
# precautions = pd.read_csv("datasets/precautions_df.csv")
# workout = pd.read_csv("datasets/workout_df.csv")
# medications = pd.read_csv("datasets/medications.csv")
#
# ##load model
# randomforest = pickle.load(open("models/randomforest.pkl", "rb"))
#
# app=Flask(__name__)
#
# ##custom methods
#
# def predict_disease(sym):
#     df = pd.read_csv("datasets/Training.csv")
#
#     from sklearn.preprocessing import LabelEncoder
#     le = LabelEncoder()
#
#     y = le.fit_transform(df['prognosis'])
#     x = df.drop(columns='prognosis')   # FIXED HERE
#
#     symp = {j: i for i, j in enumerate(x.columns)}
#     diseases = {i: j for i, j in enumerate(le.classes_)}
#
#     initial = np.zeros(len(x.columns))
#     for k in sym:
#         if k in symp:                 # safe check
#             initial[symp[k]] = 1
#
#     initial = initial.reshape(1, -1)
#     index = randomforest.predict(initial)[0]
#     return diseases[index]
#
#
# import ast






    # def predict_disease(sym):
    #     symp={j:i for i,j in enumerate(x.columns)}
    #     diseases={i:j for i,j in enumerate(le.classes_)}
    #     initial=np.zeros(len(x.columns))
    #     for k in sym:
    #         a=symp[k]
    #         initial[a]=1
    #     # return initial
    #     initial=initial.reshape(1,-1)##sicne whi;e predicting or going to model ,datat should be 2D
    #     # return randomforest.predict(initial)
    #     index=randomforest.predict(initial)[0]
    #     return diseases[index]

    # def give_description(sym):
    #     return description[description['Disease'] == sym]['Description'].values[0]
    #
    # ##values[0] converst into array
    # def give_precautions(sym):
    #     xx = precautions[precautions['Disease'] == sym].iloc[:, 2:].values[0]
    #     return xx[0], xx[1], xx[2], xx[3]
    #
    # def give_workouts(sym):
    #     listt = workout[workout['disease'] == sym].iloc[:, 3:]['workout'].iloc[:].to_list()
    #     return listt
    #
    # def give_diets(sym):
    #     diet = diets[diets['Disease'] == sym]['Diet'].values[0]
    #     return ast.literal_eval(diet)  ##Use ast.literal_eval to convert string → real list


# def dis(sym):
#     print("DEBUG disease:", sym)
#
#     # ---- Description ----
#     desc_df = description[description['Disease'] == sym]
#     if desc_df.empty:
#         return None
#     desc = desc_df['Description'].values[0]
#
#     # ---- Precautions ----
#     prec_df = precautions[precautions['Disease'] == sym]
#     if prec_df.empty:
#         return None
#     prec = prec_df.iloc[:, 2:].values[0]
#     p1, p2, p3, p4 = prec[:4]
#
#     # ---- Workouts ----
#     work_df = workout[workout['disease'] == sym]
#     work = work_df['workout'].to_list()
#
#     # ---- Diet ----
#     diet_df = diets[diets['Disease'] == sym]
#     if diet_df.empty:
#         return None
#     diet = ast.literal_eval(diet_df['Diet'].values[0])
#
#     # ---- Medications (FIXED) ----
#     med_df = medications[medications['Disease'] == sym]
#     med = med_df['Medication'].to_list() if not med_df.empty else []
#
#     return desc, p1, p2, p3, p4, work, diet, med
#
# ##creating routes
# @app.route('/')
# def index():
#     return render_template('index.html')
#
# @app.route("/predict",methods=['POST'])
# def predict():
#     if request.method=='POST':
#         inputt=request.form.get('symptoms')
#         # inputt = input("Enter symptoms (comma separated): ")
#
#         # split and clean spaces
#         inputt = [s.strip() for s in inputt.split(",")]
#
#         disease = predict_disease(inputt)
#         desc, p1, p2, p3, p4, work, diet,med = dis(disease)
#         return render_template('index.html',predict_disease=disease,dis_desc=desc,dis_prec=[p1,p2,p3,p4],dis_work=work,dis_diet=diet,medicines=med)
# @app.route('/about')
# def about():
#     return render_template('about.html')
# @app.route('/contact')
# def contact():
#     return render_template('contact.html')
#
# @app.route('/blog')
# def blog():
#     return render_template('blog.html')
# @app.route('/developer')
# def developer():
#     return render_template('developer.html')
# #main function of python
# if __name__=="__main__":
#     app.run(debug=True)
from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import pickle
import ast

# -------------------- LOAD DATA --------------------
diets = pd.read_csv("datasets/diets.csv")
description = pd.read_csv("datasets/description.csv")
precautions = pd.read_csv("datasets/precautions_df.csv")
workout = pd.read_csv("datasets/workout_df.csv")
medications = pd.read_csv("datasets/medications.csv")

# -------------------- LOAD MODEL --------------------
randomforest = pickle.load(open("models/randomforest.pkl", "rb"))

app = Flask(__name__)

# -------------------- PREDICT DISEASE --------------------
def predict_disease(symptoms):
    df = pd.read_csv("datasets/Training.csv")

    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()

    y = le.fit_transform(df['prognosis'])
    X = df.drop(columns='prognosis')

    symptom_index = {s: i for i, s in enumerate(X.columns)}
    disease_map = {i: d for i, d in enumerate(le.classes_)}

    input_vector = np.zeros(len(X.columns))

    for s in symptoms:
        if s in symptom_index:
            input_vector[symptom_index[s]] = 1

    prediction = randomforest.predict(input_vector.reshape(1, -1))[0]
    return disease_map[prediction]

# -------------------- FETCH DISEASE INFO --------------------
def dis(disease):
    # ---- Description ----
    desc_row = description[description['Disease'] == disease]
    desc = (
        desc_row['Description'].values[0]
        if not desc_row.empty
        else "No description available."
    )

    # ---- Precautions ----
    prec_row = precautions[precautions['Disease'] == disease]
    if not prec_row.empty:
        p_list = prec_row.iloc[:, 2:].values[0].tolist()
    else:
        p_list = ["No precautions available"]

    # ---- Workouts ----
    work = workout.loc[
        workout['disease'] == disease, 'workout'
    ].tolist()
    if not work:
        work = ["No workout suggestions"]

    # ---- Diet (string → list) ----
    diet_row = diets[diets['Disease'] == disease]
    if not diet_row.empty:
        diet = ast.literal_eval(diet_row['Diet'].values[0])
    else:
        diet = ["No diet plan available"]

    # ---- Medications (FIXED) ----
    med_row = medications[medications['Disease'] == disease]
    if not med_row.empty:
        med = ast.literal_eval(med_row['Medication'].values[0])
    else:
        med = ["Consult a doctor for medications"]

    return desc, p_list, work, diet, med

# -------------------- ROUTES --------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    symptoms_text = request.form.get('symptoms')

    if not symptoms_text:
        return render_template(
            'index.html',
            error="Please enter symptoms"
        )

    symptoms = [s.strip() for s in symptoms_text.split(',') if s.strip()]

    disease = predict_disease(symptoms)
    desc, prec, work, diet, med = dis(disease)

    return render_template(
        'index.html',
        predict_disease=disease,
        dis_desc=desc,
        dis_prec=prec,
        dis_work=work,
        dis_diet=diet,
        medicines=med
    )

if __name__ == "__main__":
    app.run(debug=True)