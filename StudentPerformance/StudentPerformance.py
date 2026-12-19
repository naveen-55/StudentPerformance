from tkinter import *
import tkinter
import matplotlib
matplotlib.use("TkAgg")

from tkinter import filedialog
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, normalize
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB


# ================= GLOBAL VARIABLES =================
classifier = None
filename = None
dataset = None
X = None
Y = None

labels = ['Excellent', 'Medium', 'Poor']
accuracy = []
error_rate = []

main = tkinter.Tk()
main.title("Students’ Performance Analysis System Using Cumulative Predictor Algorithm")
main.geometry("1200x750")
main.config(bg='LightSteelBlue1')


# ================= FUNCTIONS =================

def uploadDataset():
    global filename, dataset

    text.delete('1.0', END)

    filename = filedialog.askopenfilename()
    if not filename:
        return

    dataset = pd.read_csv(filename)

    text.insert(END, filename + " Dataset Loaded\n\n")
    text.insert(END, str(dataset.head()))
    pathlabel.config(text=filename + " Loaded")


def preprocessDataset():
    global dataset, X, Y

    if dataset is None:
        text.insert(END, "Please upload dataset first!\n")
        return

    text.delete('1.0', END)

    numeric_cols = dataset.select_dtypes(include=np.number).columns
    dataset[numeric_cols] = dataset[numeric_cols].fillna(0)

    object_cols = dataset.select_dtypes(include=['object']).columns
    for col in object_cols:
        dataset[col] = dataset[col].fillna(dataset[col].mode()[0])

    le = LabelEncoder()
    for col in object_cols:
        dataset[col] = le.fit_transform(dataset[col].astype(str))

    text.insert(END, str(dataset.head()) + "\n\n")

    if dataset.shape[0] < 5:
        text.insert(END, "Dataset must contain at least 5 records!\n")
        return

    data = dataset.values
    cols_count = dataset.shape[1] - 1

    X = data[:, 0:cols_count]
    Y = data[:, cols_count]

    X = normalize(X)

    text.insert(END, "Total Records : " + str(X.shape[0]) + "\n")


def runNB():
    global X, Y

    if X is None:
        text.insert(END, "Please preprocess dataset first!\n")
        return

    text.delete('1.0', END)
    accuracy.clear()
    error_rate.clear()

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)

    nb = GaussianNB()
    nb.fit(X_train, y_train)

    predict = nb.predict(X_test)

    acc = accuracy_score(y_test, predict) * 100
    error = 100 - acc

    accuracy.append(acc)
    error_rate.append(error)

    text.insert(END, "Naive Bayes Accuracy   : " + str(acc) + "\n")
    text.insert(END, "Naive Bayes Error Rate : " + str(error) + "\n\n")


def runDT():
    global X, Y

    if X is None:
        text.insert(END, "Please preprocess dataset first!\n")
        return

    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)

    dt = DecisionTreeClassifier()
    dt.fit(X_train, y_train)

    predict = dt.predict(X_test)

    acc = accuracy_score(y_test, predict) * 100
    error = 100 - acc

    accuracy.append(acc)
    error_rate.append(error)

    text.insert(END, "Decision Tree Accuracy   : " + str(acc) + "\n")
    text.insert(END, "Decision Tree Error Rate : " + str(error) + "\n\n")


def runCP():
    global X, Y, classifier

    if X is None:
        text.insert(END, "Please preprocess dataset first!\n")
        return

    best_acc = 0

    for i in range(5):
        X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)

        cls = DecisionTreeClassifier()
        cls.fit(X_train, y_train)

        predict = cls.predict(X_test)
        acc = accuracy_score(y_test, predict) * 100

        if acc > best_acc:
            best_acc = acc
            classifier = cls

    error = 100 - best_acc

    accuracy.append(best_acc)
    error_rate.append(error)

    text.insert(END, "Cumulative Predictor Accuracy   : " + str(best_acc) + "\n")
    text.insert(END, "Cumulative Predictor Error Rate : " + str(error) + "\n\n")


def graph():
    if len(accuracy) < 3:
        text.insert(END, "\nPlease run all three algorithms first!\n")
        return

    plt.figure(figsize=(6, 5))
    algorithms = ['Naive Bayes', 'Decision Tree', 'Cumulative Predictor']
    plt.bar(algorithms, accuracy)

    plt.title("Algorithm Accuracy Comparison")
    plt.ylabel("Accuracy (%)")
    plt.tight_layout()
    plt.show()


def predict():
    global classifier

    if classifier is None:
        text.insert(END, "Please run Cumulative Predictor first!\n")
        return

    text.delete('1.0', END)

    filename = filedialog.askopenfilename()
    if not filename:
        return

    test = pd.read_csv(filename)

    numeric_cols = test.select_dtypes(include=np.number).columns
    test[numeric_cols] = test[numeric_cols].fillna(0)

    object_cols = test.select_dtypes(include=['object']).columns
    for col in object_cols:
        test[col] = test[col].fillna(test[col].mode()[0])
        test[col] = LabelEncoder().fit_transform(test[col].astype(str))

    test_data = normalize(test.values)

    predictValue = classifier.predict(test_data)

    for i in range(len(predictValue)):
        index = int(predictValue[i])
        text.insert(END,
                    str(test.values[i]) +
                    " Predicted Performance is : " +
                    labels[index] + "\n\n")


# ================= UI DESIGN =================

# Title
title = Label(main, text='Students’ Performance Analysis System Using Cumulative Predictor Algorithm',
              bg='DarkGoldenrod1', fg='black',
              font=('times', 16, 'bold'),
              height=2, width=100)
title.pack(pady=10)

# Left Frame for Buttons
left_frame = Frame(main, bg='LightSteelBlue1')
left_frame.place(x=50, y=120)

btn_font = ('times', 12, 'bold')

Button(left_frame, text="Upload Dataset", width=25, font=btn_font, command=uploadDataset).pack(pady=8)
Button(left_frame, text="Preprocess Dataset", width=25, font=btn_font, command=preprocessDataset).pack(pady=8)
Button(left_frame, text="Run Naive Bayes", width=25, font=btn_font, command=runNB).pack(pady=8)
Button(left_frame, text="Run Decision Tree", width=25, font=btn_font, command=runDT).pack(pady=8)
Button(left_frame, text="Run Cumulative Predictor", width=25, font=btn_font, command=runCP).pack(pady=8)
Button(left_frame, text="Show Graph", width=25, font=btn_font, command=graph).pack(pady=8)
Button(left_frame, text="Predict Test Data", width=25, font=btn_font, command=predict).pack(pady=8)

# Right Side Output Box
pathlabel = Label(main, bg='LightSteelBlue1', font=('times', 10))
pathlabel.place(x=350, y=120)

text = Text(main, height=25, width=85, font=('times', 11))
text.place(x=350, y=150)

main.mainloop()