import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import joblib

# Charger scaler, ton modèle, ton theta et tes fonctions
scaler = joblib.load("scaler.pkl")  
theta_final = np.load("theta.npy")
Train = np.load("Train.npy", allow_pickle=True)
X_Train = np.load("X_Train.npy", allow_pickle=True)
Y_Train = np.load("Y_Train.npy", allow_pickle=True)

def model(X,theta):
    return X.dot(theta)

# Données d'entrainement pour KNN 
def distance_euclidienne(a,b): 
    return np.sqrt(np.sum((a-b)**2))
def  knn_predict(x_new, k):
    distances=[]
    for i in range(len(Train)):                                            # distance avec tous les points d'entrainemant
        d = distance_euclidienne(x_new,X_Train[i])           
        distances.append(d)
    K_proches = np.argsort(distances)[:k]                                  # on selectionne les K plus petits elements de la liste "distances" par leurs indices!!
    K_proches_classe = Y_Train[K_proches]                                  # classes associées aux indices
    value,count = np.unique( K_proches_classe,return_counts=True)          # deux tableaux : un avec les elements et un autre avec le nombre occurence de chaque element
    classe_maj = np.argmax(count)                                          # recuperer la classe majoritaire
    return value[classe_maj]


def calculer():
    try:
        VIB = float(entries["Vibration"].get())
        TEMP = float(entries["Temperature"].get())
        PRES = float(entries["Pressure"].get())
        EFD_val = float(entries["EFD"].get())
        TYPE_val = type_var.get()

        X_NEW = [VIB, TEMP, PRES, EFD_val, TYPE_val]

        # Normalisation
        X_NEW_norm = scaler.transform([X_NEW])
        X_NEW_norm = np.hstack((X_NEW_norm, np.ones((1,1))))

        # Prédiction heures
        NBR_HEURE = model(X_NEW_norm, theta_final)[0]

        jours = int(NBR_HEURE // 24)
        heures = int(NBR_HEURE % 24)
        minutes = int((NBR_HEURE - int(NBR_HEURE)) * 60)

        TRAP = f"{jours} jours {heures} heures {minutes} minutes"

        classe = knn_predict(X_NEW,3)

        resultat_label.config(
            text=f"Classe de la machine : {classe}\nTemps restant avant panne : {TRAP}"
        )

    except ValueError:
        messagebox.showerror("Erreur:", "Entrée invalide !")

# ------------------ INTERFACE ------------------

app = tk.Tk()
app.title("MAINTENANCE PREDICTIVE")
app.geometry("600x400")
app.configure(bg="#502018")

# Style pour les labels
label_style = {"bg": "#502018", "fg": "white", "font": ("Arial", 12)}

# Liste des champs
fields = ["Vibration", "Temperature", "Pressure", "EFD"]
entries = {}

row = 0
for field in fields:
    tk.Label(app, text=field, **label_style).grid(row=row, column=0, padx=20, pady=10, sticky="e")
    entry = tk.Entry(app, width=25)
    entry.grid(row=row, column=1, padx=20, pady=10, sticky="w")
    entries[field] = entry
    row += 1

# Type de machine
tk.Label(app, text="Type de machine (0 pour engine,1 gear et 2 pour hydraulic)", **label_style).grid(row=row, column=0, padx=20, pady=10, sticky="e")
type_var = tk.IntVar()
ttk.Combobox(app, textvariable=type_var, values=[0, 1, 2], width=22).grid(row=row, column=1, padx=20, pady=10, sticky="w")
row += 1

# Bouton prédire
tk.Button(app, text="Prédire la panne de cette machine", command=calculer, bg="#4fa3f7", fg="white",
          font=("Arial", 12, "bold")).grid(row=row, column=0, columnspan=2, pady=20)

row += 1
# Label résultat
resultat_label = tk.Label(app, text="", bg="#502018", fg="white", font=("Arial", 12, "bold"))
resultat_label.grid(row=row, column=0, columnspan=2, pady=10)

app.mainloop()

