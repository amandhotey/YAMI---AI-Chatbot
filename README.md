# 🤖 YAMI - AI Chatbot  

YAMI is a chatbot built in **Python** with two modes:  
1. **Rule-based chatbot** (Phase 1)  
2. **AI-powered chatbot using HuggingFace DialoGPT** (Phase 2)  

The project has a **Streamlit Web UI** for easy interaction.  

---

## 🚀 Features
- Rule-based chatbot (simple intent matching)  
- AI-powered chatbot with HuggingFace DialoGPT  
- Streamlit UI with chat history  
- "Clear Chat" button  
- Modular code structure (`app_ai.py`, `app.py`, `nlp_utils.py`, etc.)  

---

## 🛠️ Installation  

1. Clone the repository  
```bash
git clone https://github.com/<your-username>/Project-YAMI.git
cd Project-YAMI
````

2. Create a virtual environment

```bash
python -m venv venv
```

3. Activate the environment

* Windows:

```bash
venv\Scripts\activate
```

* Linux/Mac:

```bash
source venv/bin/activate
```

4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Chatbot

### Rule-based (Phase 1)

```bash
streamlit run app.py
```

### AI-powered (Phase 2 - HuggingFace DialoGPT)

```bash
streamlit run app_ai.py
```

---

## 📸 Screenshots

### Rule-based chatbot

![Rule-based chatbot screenshot](screenshots/rule_based.png)

### AI-powered chatbot

![AI-powered chatbot screenshot](screenshots/ai_mode.png)

---

## 📂 Project Structure

```
Project-YAMI/
│── app.py           # Rule-based chatbot
│── app_ai.py        # AI-powered chatbot
│── nlp_utils.py     # NLP helper functions
│── intents.json     # Training data for rule-based bot
│── requirements.txt # Dependencies
│── README.md        # Project documentation
│── screenshots/     # UI screenshots
```

---

## 📌 Future Improvements

* Add more intents for rule-based bot
* Train a custom AI model
* Deploy chatbot on **HuggingFace Spaces / Streamlit Cloud**
* Add voice input/output support

---

## 👨‍💻 Author

**Aman Dhotey**
🚀 Learning Python, AI, and Cloud | Building cool projects like YAMI