import tkinter as tk
from tkinter import messagebox
import csv
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pandas as pd
from datetime import datetime

def preprocess_text(text):

    print("\n========== NLP PREPROCESSING ==========")

    # Lowercase
    text = text.lower()
    print("\n1. Lowercase:")
    print(text)

    # Punctuation Removal
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    print("\n2. Punctuation Removal:")
    print(text)

    # Tokenization
    words = text.split()
    print("\n3. Tokenization:")
    print(words)

    # Stopword Removal
    stop_words = set(stopwords.words("english"))

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    print("\n4. Stopword Removal:")
    print(filtered_words)

    # Stemming
    stemmer = PorterStemmer()

    stemmed_words = [
        stemmer.stem(word)
        for word in filtered_words
    ]

    print("\n5. Stemming:")
    print(stemmed_words)

    # Lemmatization
    lemmatizer = WordNetLemmatizer()

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in filtered_words
    ]

    print("\n6. Lemmatization:")
    print(lemmatized_words)

    # POS Tagging
    pos_tags = pos_tag(lemmatized_words)

    print("\n7. POS Tagging:")
    print(pos_tags)

    print("\n======================================")

    return pos_tags

data = pd.read_csv("training_data.csv")

data["processed"] = data["complaint"].apply(
    lambda text: " ".join(
        word for word, tag in preprocess_text(text)
    )
)

X = data["processed"]
y = data["category"]

vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

classifier = MultinomialNB()
classifier.fit(X_vectorized, y)

from collections import deque


def bfs_route(category):
    graph = {
        "Campus Office": ["IT", "Infrastructure", "Finance", "Academic", "Transport"],
        "IT": ["Technical Support"],
        "Infrastructure": ["Maintenance"],
        "Finance": ["Accounts"],
        "Academic": ["Examination Cell"],
        "Transport": ["Transport Office"]
    }

    queue = deque(["Campus Office"])
    visited = set()

    while queue:
        current = queue.popleft()

        if current == category:
            return graph[current][0]

        if current not in visited:
            visited.add(current)

            for neighbour in graph.get(current, []):
                queue.append(neighbour)

    return "General Campus Office"

window = tk.Tk()

result_label = tk.Label(
    window,
    text="",
    font=("Arial", 11, "bold"),
    justify="left"
)
result_label.pack(pady=10)

def show_dashboard():
    dashboard = tk.Toplevel(window)
    dashboard.title("CampusShield AI - Dashboard")
    dashboard.geometry("500x400")

    title = tk.Label(
        dashboard,
        text="CampusShield AI Dashboard",
        font=("Arial", 16, "bold")
    )
    title.pack(pady=15)

    with open("complaints.csv", "r", encoding="utf-8") as file:
        rows = list(csv.reader(file))

    total = len(rows) - 1

    category_count = {}

    for row in rows[1:]:
        if len(row) >= 5:
            category = row[2]
        elif len(row) >= 2:
            category = row[1]
        else:
            continue

        category_count[category] = category_count.get(category, 0) + 1

    stats = f"Total Complaints: {total}\n\n"

    for category, count in category_count.items():
        stats += f"{category}: {count}\n"

    stats_label = tk.Label(
        dashboard,
        text=stats,
        font=("Arial", 12),
        justify="left"
    )
    stats_label.pack(pady=20)

def admin_panel():
    admin = tk.Toplevel(window)
    admin.title("CampusShield AI - Admin Panel")
    admin.geometry("600x500")

    title = tk.Label(
        admin,
        text="College Admin Panel",
        font=("Arial", 18, "bold")
    )
    title.pack(pady=15)

    id_label = tk.Label(
        admin,
        text="Enter Complaint ID:",
        font=("Arial", 11, "bold")
    )
    id_label.pack(pady=(10, 5))

    id_box = tk.Entry(
        admin,
        width=40,
        font=("Arial", 11)
    )
    id_box.pack()

    status_label = tk.Label(
        admin,
        text="Select Status:",
        font=("Arial", 11, "bold")
    )
    status_label.pack(pady=(15, 5))

    status_var = tk.StringVar(value="Under Review")

    status_menu = tk.OptionMenu(
        admin,
        status_var,
        "Submitted",
        "Under Review",
        "Resolved"
    )
    status_menu.config(font=("Arial", 11))
    status_menu.pack()

    response_label = tk.Label(
        admin,
        text="College Response:",
        font=("Arial", 11, "bold")
    )
    response_label.pack(pady=(15, 5))

    response_box = tk.Text(
        admin,
        height=7,
        width=60,
        font=("Arial", 11)
    )
    response_box.pack(pady=5)

    def update_complaint():

        complaint_id = id_box.get().strip()
        new_status = status_var.get()
        college_response = response_box.get(
            "1.0",
            tk.END
        ).strip()

        if complaint_id == "":
            messagebox.showwarning(
                "Warning",
                "Please enter Complaint ID!"
            )
            return

        if college_response == "":
            messagebox.showwarning(
                "Warning",
                "Please enter College Response!"
            )
            return

        with open(
            "complaints.csv",
            "r",
            encoding="utf-8"
        ) as file:

            rows = list(csv.reader(file))

        found = False

        for row in rows[1:]:

            if len(row) >= 1 and row[0] == complaint_id:

                while len(row) < 6:
                    row.append("")

                row[4] = new_status
                row[5] = college_response

                found = True
                break

        if not found:
            messagebox.showerror(
                "Not Found",
                "Complaint ID not found!"
            )
            return

        rows[0] = [
            "complaint_id",
            "complaint",
            "category",
            "department",
            "status",
            "response"
        ]

        with open(
            "complaints.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)
            writer.writerows(rows)

        messagebox.showinfo(
            "Updated",
            "Complaint status and response updated successfully!"
        )

        id_box.delete(0, tk.END)
        response_box.delete("1.0", tk.END)

    update_button = tk.Button(
        admin,
        text="Update Complaint",
        font=("Arial", 11, "bold"),
        command=update_complaint
    )
    update_button.pack(pady=20)

def track_complaint():
    tracker = tk.Toplevel(window)
    tracker.title("CampusShield AI - Track Complaint")
    tracker.geometry("600x450")

    title = tk.Label(
        tracker,
        text="Track Your Complaint",
        font=("Arial", 18, "bold")
    )
    title.pack(pady=20)

    id_label = tk.Label(
        tracker,
        text="Enter Complaint ID:",
        font=("Arial", 11, "bold")
    )
    id_label.pack(pady=5)

    id_box = tk.Entry(
        tracker,
        width=40,
        font=("Arial", 11)
    )
    id_box.pack(pady=5)

    result = tk.Label(
        tracker,
        text="",
        font=("Arial", 11),
        justify="left",
        wraplength=500
    )
    result.pack(pady=20)

    def search_complaint():

        complaint_id = id_box.get().strip()

        if complaint_id == "":
            messagebox.showwarning(
                "Warning",
                "Please enter Complaint ID!"
            )
            return

        with open(
            "complaints.csv",
            "r",
            encoding="utf-8"
        ) as file:

            rows = list(csv.reader(file))

        for row in rows[1:]:

            if len(row) >= 1 and row[0] == complaint_id:

                category = row[2]
                department = row[3]
                status = row[4]

                if len(row) >= 6:
                    response = row[5]
                else:
                    response = "No college response available yet."

                result.config(
                    text=f"Complaint Found!\n\n"
                         f"Complaint ID: {complaint_id}\n"
                         f"Category: {category}\n"
                         f"Department: {department}\n"
                         f"Status: {status}\n\n"
                         f"College Response:\n"
                         f"{response}"
                )

                return

        result.config(
            text="Complaint ID not found.\n"
                 "Please check the Complaint ID and try again."
        )

    search_button = tk.Button(
        tracker,
        text="Track Complaint",
        font=("Arial", 11, "bold"),
        command=search_complaint
    )
    search_button.pack(pady=10)


dashboard_button = tk.Button(
    window,
    text="View Dashboard",
    font=("Arial", 11, "bold"),
    command=show_dashboard
)
dashboard_button.pack(pady=10)

admin_button = tk.Button(
    window,
    text="Admin Panel",
    font=("Arial", 11, "bold"),
    command=admin_panel
)
admin_button.pack(pady=5)

track_button = tk.Button(
    window,
    text="Track Complaint",
    font=("Arial", 11, "bold"),
    command=track_complaint
)
track_button.pack(pady=5)


def submit_complaint():
    complaint = complaint_box.get("1.0", tk.END).strip()

    complaint_id = "INC-" + datetime.now().strftime("%Y%m%d%H%M%S")

    if complaint == "":
        messagebox.showwarning(
            "Warning",
            "Please enter your complaint!"
        )
    else:
        print("Complaint:", complaint)

        processed_words = preprocess_text(complaint)
        print("Processed Complaint:", processed_words)

        processed_complaint = " ".join(
    word for word, tag in preprocess_text(complaint)
)

        prediction = classifier.predict( 
            vectorizer.transform([processed_complaint])
)


        print("Predicted Category:", prediction[0])

        department = bfs_route(prediction[0])

        print("Assigned Department:", department)  

        result_label.config(
            text=f"Complaint Registered Successfully!\n\n"
                 f"Complaint ID: {complaint_id}\n"
                 f"Category: {prediction[0]}\n"
                 f"Department: {department}\n"
                 f"Status: Submitted\n\n"
                 f"College Response:\n"
                 f"Your complaint has been successfully registered and "
                 f"forwarded to the {department} department for further action."
)


        with open("complaints.csv", "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)

            writer.writerow([
               complaint_id,
               complaint,
               prediction[0],
               department,
               "Submitted"
    ])


        messagebox.showinfo(
            "Complaint Submitted",
            "Your complaint has been submitted successfully!"
        )
window.title("CampusShield AI")
window.geometry("800x500")

title = tk.Label(
    window,
    text="CampusShield AI",
    font=("Arial", 24, "bold")
)

title.pack(pady=30)

subtitle = tk.Label(
    window,
    text="Smart Campus Complaint Management System",
    font=("Arial", 14)
)

subtitle.pack()

complaint_label = tk.Label(
    window,
    text="Enter your complaint:",
    font=("Arial", 13, "bold")
)

complaint_label.pack(pady=(30, 5))


complaint_box = tk.Text(
    window,
    height=6,
    width=70,
    font=("Arial", 12)
)

complaint_box.pack(pady=10)

submit_button = tk.Button(
    window,
    text="Submit Complaint",
    font=("Arial", 12, "bold"),
    command=submit_complaint
)

submit_button.pack(pady=10)

window.mainloop()