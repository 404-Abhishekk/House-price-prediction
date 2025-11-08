import pandas as pd
from tensorflow import keras
import tkinter as tk
from tkinter import messagebox

model = keras.models.load_model("house_price_predictor.h5")

data = pd.read_csv("House Price Prediction Dataset.csv")
if "Id" in data.columns:
    data = data.drop("Id", axis=1)

categorical_cols = ["Location", "Condition", "Garage"]
X = data.drop("Price", axis=1)
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

def predict_price():
    try:
        Area = float(area_entry.get())
        Beds = int(bed_entry.get())
        Bath = int(bath_entry.get())
        Floor = int(floor_entry.get())
        Year = int(year_entry.get())
        Location = location_var.get()
        Condition = condition_var.get()
        Garage = garage_var.get()

        new_house = pd.DataFrame([{
            "Area": Area,
            "Bedrooms": Beds,
            "Bathrooms": Bath,
            "Floors": Floor,
            "YearBuilt": Year,
            "Location": Location,
            "Condition": Condition,
            "Garage": Garage
        }])

        new_house = pd.get_dummies(new_house, columns=categorical_cols, drop_first=True)
        new_house = new_house.reindex(columns=X.columns, fill_value=0)

        predicted_price = model.predict(new_house)
        price = f"Predicted House Price: ${predicted_price[0][0]:,.2f}"
        messagebox.showinfo("Prediction Result", price)

    except Exception as e:
        messagebox.showerror("Error", f"Invalid input: {e}")

root = tk.Tk()
root.title("🏠 House Price Predictor")
root.geometry("400x600")
root.config(bg="#f0f4f7")

title = tk.Label(root, text="House Price Predictor", font=("Arial", 18, "bold"), bg="#f0f4f7", fg="#333")
title.pack(pady=15)

def create_label(text):
    return tk.Label(root, text=text, bg="#f0f4f7", fg="#222", font=("Arial", 11, "bold"))

create_label("Area (sqft):").pack()
area_entry = tk.Entry(root, width=30)
area_entry.pack()

create_label("Bedrooms:").pack()
bed_entry = tk.Entry(root, width=30)
bed_entry.pack()

create_label("Bathrooms:").pack()
bath_entry = tk.Entry(root, width=30)
bath_entry.pack()

create_label("Floors:").pack()
floor_entry = tk.Entry(root, width=30)
floor_entry.pack()

create_label("Year Built:").pack()
year_entry = tk.Entry(root, width=30)
year_entry.pack()

create_label("Location:").pack()
location_var = tk.StringVar(value="Urban")
tk.OptionMenu(root, location_var, "Urban", "Rural", "Suburban", "Downtown").pack()

create_label("Condition:").pack()
condition_var = tk.StringVar(value="Good")
tk.OptionMenu(root, condition_var, "Excellent", "Good", "Poor").pack()

create_label("Garage:").pack()
garage_var = tk.StringVar(value="Yes")
tk.OptionMenu(root, garage_var, "Yes", "No").pack()

tk.Button(root, text="Predict Price", font=("Arial", 12, "bold"), bg="#007b5e", fg="white",
          padx=10, pady=5, command=predict_price).pack(pady=25)

footer = tk.Label(root, text="Project Group 3", bg="#f0f4f7", fg="#555", font=("Arial", 9))
footer.pack(side="bottom", pady=10)

root.mainloop()