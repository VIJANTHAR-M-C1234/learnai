# 🎓 LearnAI — Personalised AI Study Companion

> A fully-featured student web app with login, dashboard, AI study tools, quizzes, notes, streak tracker, and Pomodoro timer — all in one single HTML file, ready to host anywhere.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-brightgreen?style=for-the-badge)](https://yourusername.github.io/learnai)
[![Made with](https://img.shields.io/badge/Made%20with-HTML%20CSS%20JS-orange?style=for-the-badge)]()
[![Backend](https://img.shields.io/badge/Backend-Python%20Flask-blue?style=for-the-badge)]()

---

## ✨ What is LearnAI?

LearnAI is a student-first web application that gives every student a **personalised study experience**. It uses AI to adapt to how you learn, tracks your progress, and gives you all the tools you need — right in your browser.

### 🔥 Key Features

| Feature | Description |
|---|---|
| 🔐 **Login & Register** | Personal accounts — data saves across sessions |
| 📊 **Student Dashboard** | Full progress view at a glance — streak, quiz avg, topics, notes |
| 🧠 **5 AI Study Tools** | Performance predictor, difficulty adapter, study planner, style detector, topic recommender |
| ⏱️ **Pomodoro Timer** | 25/5/15 min sessions with task list |
| 🔥 **Streak Tracker** | Study calendar, current & best streak, subject goals |
| 📝 **Smart Notes** | Save notes by subject, browse & reload anytime |
| 🧠 **Quick Quizzes** | 8 questions per subject with explanations |
| 👤 **Editable Profile** | Change name, grade, password anytime |
| 🎬 **Welcome Popup** | Animated cinematic intro for new visitors |

---

## 🚀 Quick Start — Frontend Only (No Setup Needed)

The entire student-facing app is a **single HTML file**. No server required.

1. Download `frontend/index.html`
2. Open it in any browser
3. Register an account and start studying!

All data is saved in your browser's `localStorage` — no server needed.

---

## 🌐 Host for Free on GitHub Pages

```bash
# 1. Fork or clone this repo
git clone https://github.com/yourusername/learnai.git
cd learnai

# 2. Copy index.html to root (for GitHub Pages)
cp frontend/index.html index.html

# 3. Push to GitHub
git add .
git commit -m "Deploy LearnAI"
git push origin main

# 4. Enable GitHub Pages
# Go to: Settings → Pages → Source → main branch → Save
# Your site will be live at: https://yourusername.github.io/learnai
```

---

## 🐍 Run the Python Backend (Optional)

The backend provides real ML model inference via Flask API. The frontend works without it (uses client-side simulation), but the backend gives true ML predictions.

```bash
# Navigate to backend folder
cd backend

# Install dependencies
pip install -r requirements.txt

# Run the server
python app.py

# Open in browser
# http://localhost:5001
```

### Backend API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serve frontend |
| POST | `/api/learning-style` | K-Means learning style detection |
| POST | `/api/performance` | Random Forest performance prediction |
| POST | `/api/difficulty` | Logistic Regression difficulty adapter |
| POST | `/api/study-time` | Linear Regression study planner |
| POST | `/api/recommend` | Cosine Similarity topic recommender |

---

## 🤖 ML Algorithms Inside

| Tool | Algorithm | Accuracy |
|---|---|---|
| Learning Style Detector | K-Means Clustering (k=4) | 92% |
| Performance Predictor | Random Forest (150 trees) | 73% |
| Difficulty Adapter | Logistic Regression (OvR) | 92% |
| Study Time Optimizer | Linear Regression | R² 97% |
| Topic Recommender | Cosine Similarity | 95% |

---

## 📁 Project Structure

```
learnai/
├── index.html              ← GitHub Pages entry point
├── README.md
├── .gitignore
│
├── frontend/
│   └── index.html          ← Full student app (login + dashboard + all tools)
│
├── backend/
│   ├── app.py              ← Flask API server
│   ├── ml_engine.py        ← All 5 ML models
│   └── requirements.txt
│
└── docs/
    └── DEPLOYMENT.md       ← Detailed hosting guide
```

---

## 📚 Subjects Covered

📐 Mathematics · ⚛️ Physics · 💻 Computer Science · 🧪 Chemistry · 🧬 Biology · 📚 English

**48 topics total** across 6 subjects with full quiz banks.

---

## 👨‍💻 Tech Stack

**Frontend:** Pure HTML5, CSS3, Vanilla JavaScript — zero dependencies, zero frameworks
**Backend:** Python 3.10+, Flask, Scikit-learn, NumPy, Pandas
**Storage:** Browser localStorage (frontend) — no database needed
**Hosting:** GitHub Pages (free), Netlify, Vercel, or any static host

---

## 📄 License

MIT License — free to use, share, and modify.

---

*Built with ❤️ for students everywhere.*
