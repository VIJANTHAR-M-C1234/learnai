"""
ML Engine — Personalised Learning System
=========================================
Algorithms used:
  1. K-Means Clustering       → Learning Style Detection
  2. Random Forest Classifier → Performance Prediction
  3. Cosine Similarity        → Smart Topic Recommendation
  4. Logistic Regression      → Difficulty Level Adaptation
  5. Linear Regression        → Study Time Optimization
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# SUBJECTS & TOPICS
# ─────────────────────────────────────────────────────────────
SUBJECTS = {
    "Mathematics": {
        "icon": "📐", "color": "#f43f5e",
        "topics": ["Algebra", "Calculus", "Statistics", "Geometry", "Linear Algebra", "Probability", "Number Theory", "Trigonometry"]
    },
    "Physics": {
        "icon": "⚛️", "color": "#f97316",
        "topics": ["Mechanics", "Electromagnetism", "Thermodynamics", "Optics", "Quantum Physics", "Wave Motion", "Gravitation", "Modern Physics"]
    },
    "Computer Science": {
        "icon": "💻", "color": "#8b5cf6",
        "topics": ["Data Structures", "Algorithms", "Machine Learning", "Databases", "Networks", "Operating Systems", "Web Dev", "Cybersecurity"]
    },
    "Chemistry": {
        "icon": "🧪", "color": "#06b6d4",
        "topics": ["Organic Chemistry", "Inorganic Chemistry", "Physical Chemistry", "Electrochemistry", "Thermochemistry", "Atomic Structure", "Bonding", "Reactions"]
    },
    "Biology": {
        "icon": "🧬", "color": "#10b981",
        "topics": ["Cell Biology", "Genetics", "Ecology", "Evolution", "Human Anatomy", "Microbiology", "Biochemistry", "Botany"]
    },
    "English": {
        "icon": "📚", "color": "#f59e0b",
        "topics": ["Grammar", "Literature", "Creative Writing", "Poetry", "Essay Writing", "Comprehension", "Vocabulary", "Public Speaking"]
    },
}

LEARNING_STYLES = ["Visual Learner 👀", "Auditory Learner 🎵", "Read/Write Learner 📝", "Kinesthetic Learner 🤸"]
DIFFICULTY_LEVELS = ["Beginner", "Intermediate", "Advanced", "Expert"]


# ─────────────────────────────────────────────────────────────
# DATA GENERATORS
# ─────────────────────────────────────────────────────────────

def gen_learning_style_data(n=800):
    """
    Features: visual_pref, audio_pref, reading_pref, hands_on_pref,
              video_time, note_taking, quiz_attempts, diagram_usage
    """
    styles = []
    for i in range(n):
        s = i % 4
        if s == 0:   # Visual
            X = [np.random.normal(8,1.2), np.random.normal(4,1.5), np.random.normal(5,1.5),
                 np.random.normal(5,1.5), np.random.normal(70,15), np.random.normal(4,1.5),
                 np.random.normal(5,1.5), np.random.normal(8,1.2)]
        elif s == 1: # Auditory
            X = [np.random.normal(4,1.5), np.random.normal(9,1), np.random.normal(4,1.5),
                 np.random.normal(5,1.5), np.random.normal(80,15), np.random.normal(3,1.5),
                 np.random.normal(4,1.5), np.random.normal(4,1.5)]
        elif s == 2: # Read/Write
            X = [np.random.normal(5,1.5), np.random.normal(4,1.5), np.random.normal(9,1),
                 np.random.normal(4,1.5), np.random.normal(30,15), np.random.normal(9,1),
                 np.random.normal(7,1.5), np.random.normal(4,1.5)]
        else:        # Kinesthetic
            X = [np.random.normal(5,1.5), np.random.normal(5,1.5), np.random.normal(4,1.5),
                 np.random.normal(9,1), np.random.normal(40,15), np.random.normal(5,1.5),
                 np.random.normal(8,1), np.random.normal(6,1.5)]
        styles.append([np.clip(x, 1, 10) if j != 4 else np.clip(x, 0, 120) for j, x in enumerate(X)])
    return np.array(styles)

def gen_performance_data(n=1000):
    """
    Features: study_hours_daily, quiz_avg_score, assignments_completed,
              attendance_rate, learning_style(0-3), previous_grade,
              difficulty_level(0-3), topic_interest(1-10)
    Target: 0=Struggling, 1=Average, 2=Good, 3=Excellent
    """
    X, y = [], []
    for _ in range(n):
        study = np.random.uniform(0.5, 8)
        quiz = np.random.uniform(30, 100)
        assignments = np.random.uniform(40, 100)
        attendance = np.random.uniform(50, 100)
        style = np.random.randint(0, 4)
        prev_grade = np.random.uniform(30, 100)
        difficulty = np.random.randint(0, 4)
        interest = np.random.uniform(1, 10)

        score = (study * 4 + quiz * 0.3 + assignments * 0.2 +
                 attendance * 0.1 + prev_grade * 0.2 + interest * 2 - difficulty * 3)
        score += np.random.normal(0, 5)

        if score < 45: label = 0
        elif score < 65: label = 1
        elif score < 80: label = 2
        else: label = 3

        X.append([study, quiz, assignments, attendance, style, prev_grade, difficulty, interest])
        y.append(label)
    return np.array(X), np.array(y)

def gen_difficulty_data(n=1000):
    """
    Features: quiz_score, time_spent_per_topic, mistakes_rate, help_requests,
              completion_rate, consecutive_correct
    Target: recommended difficulty level (0-3)
    """
    X, y = [], []
    for _ in range(n):
        quiz = np.random.uniform(20, 100)
        time = np.random.uniform(5, 60)
        mistakes = np.random.uniform(0, 80)
        help_req = np.random.uniform(0, 10)
        completion = np.random.uniform(30, 100)
        consecutive = np.random.uniform(0, 20)

        score = quiz * 0.4 + completion * 0.2 - mistakes * 0.25 + consecutive * 1.5 - help_req * 2
        score += np.random.normal(0, 3)

        if score < 25: label = 0
        elif score < 45: label = 1
        elif score < 65: label = 2
        else: label = 3

        X.append([quiz, time, mistakes, help_req, completion, consecutive])
        y.append(label)
    return np.array(X), np.array(y)

def gen_study_time_data(n=1000):
    """
    Features: topic_difficulty(0-3), current_proficiency(1-10),
              days_to_exam, target_score, learning_style(0-3)
    Target: recommended study hours per day
    """
    X, y = [], []
    for _ in range(n):
        diff = np.random.randint(0, 4)
        prof = np.random.uniform(1, 10)
        days = np.random.uniform(3, 60)
        target = np.random.uniform(60, 100)
        style = np.random.randint(0, 4)

        hours = (diff * 0.8 + (10 - prof) * 0.4 + (target - 60) * 0.05 + (30 / days)) * 1.2
        hours += np.random.normal(0, 0.4)
        hours = np.clip(hours, 0.5, 10)

        X.append([diff, prof, days, target, style])
        y.append(hours)
    return np.array(X), np.array(y)


# ─────────────────────────────────────────────────────────────
# TOPIC RECOMMENDATION ENGINE (Cosine Similarity)
# ─────────────────────────────────────────────────────────────
def build_topic_matrix():
    """
    Build a student×topic interaction matrix for collaborative filtering.
    Returns topic-topic similarity matrix.
    """
    all_topics = []
    for subj, data in SUBJECTS.items():
        for t in data["topics"]:
            all_topics.append(f"{subj}::{t}")

    n_students = 300
    n_topics = len(all_topics)

    # Simulate student engagement scores (0-10) with sparsity
    matrix = np.zeros((n_students, n_topics))
    for s in range(n_students):
        # Each student is interested in a cluster of topics
        fav_subject = np.random.randint(0, 6)
        start = fav_subject * 8
        for t in range(n_topics):
            if start <= t < start + 8:
                matrix[s, t] = np.random.uniform(4, 10)
            elif np.random.random() < 0.15:
                matrix[s, t] = np.random.uniform(1, 5)

    # Topic-topic cosine similarity
    sim_matrix = cosine_similarity(matrix.T)
    return all_topics, sim_matrix

# ─────────────────────────────────────────────────────────────
# TRAIN ALL MODELS
# ─────────────────────────────────────────────────────────────
def train_all():
    print("🎓 Training Personalised Learning ML Models...")

    models = {}

    # 1. K-Means: Learning Style Clustering
    print("  [K-Means] Learning Style Detector...")
    ls_data = gen_learning_style_data(800)
    scaler_ls = StandardScaler()
    ls_scaled = scaler_ls.fit_transform(ls_data)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    kmeans.fit(ls_scaled)
    models["learning_style"] = {"model": kmeans, "scaler": scaler_ls, "algorithm": "K-Means Clustering (k=4)"}

    # 2. Random Forest: Performance Prediction
    print("  [Random Forest] Performance Predictor...")
    Xp, yp = gen_performance_data(1000)
    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(Xp, yp, test_size=0.2, random_state=42)
    rf_pipe = Pipeline([('sc', StandardScaler()), ('rf', RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight='balanced'))])
    rf_pipe.fit(Xp_tr, yp_tr)
    acc_perf = accuracy_score(yp_te, rf_pipe.predict(Xp_te))
    models["performance"] = {"model": rf_pipe, "accuracy": round(acc_perf*100, 1), "algorithm": "Random Forest (150 trees)"}

    # 3. Logistic Regression: Difficulty Adaptation
    print("  [Logistic Regression] Difficulty Adapter...")
    Xd, yd = gen_difficulty_data(1000)
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.2, random_state=42)
    lr_pipe = Pipeline([('sc', StandardScaler()), ('lr', LogisticRegression(C=1.0, max_iter=500, random_state=42))])
    lr_pipe.fit(Xd_tr, yd_tr)
    acc_diff = accuracy_score(yd_te, lr_pipe.predict(Xd_te))
    models["difficulty"] = {"model": lr_pipe, "accuracy": round(acc_diff*100, 1), "algorithm": "Logistic Regression (L2, OvR)"}

    # 4. Linear Regression: Study Time Optimizer
    print("  [Linear Regression] Study Time Optimizer...")
    Xs, ys = gen_study_time_data(1000)
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(Xs, ys, test_size=0.2, random_state=42)
    linr_pipe = Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())])
    linr_pipe.fit(Xs_tr, ys_tr)
    r2 = linr_pipe.score(Xs_te, ys_te)
    models["study_time"] = {"model": linr_pipe, "r2": round(r2*100, 1), "algorithm": "Linear Regression"}

    # 5. Topic Recommender (Cosine Similarity)
    print("  [Cosine Similarity] Topic Recommender...")
    topics, sim_matrix = build_topic_matrix()
    models["recommender"] = {"topics": topics, "similarity": sim_matrix, "algorithm": "Cosine Similarity (Collaborative Filtering)"}

    print("✅ All models ready!")
    return models


# ─────────────────────────────────────────────────────────────
# PREDICTION FUNCTIONS
# ─────────────────────────────────────────────────────────────

def detect_learning_style(models, answers):
    """
    answers: dict with keys visual_pref, audio_pref, reading_pref,
             hands_on_pref, video_time, note_taking, quiz_attempts, diagram_usage
    """
    feature_order = ["visual_pref", "audio_pref", "reading_pref", "hands_on_pref",
                     "video_time", "note_taking", "quiz_attempts", "diagram_usage"]
    X = np.array([[float(answers[k]) for k in feature_order]])
    m = models["learning_style"]
    scaled = m["scaler"].transform(X)
    cluster = int(m["model"].predict(scaled)[0])

    # Map cluster to style by closest centroid characteristics
    centroids = m["model"].cluster_centers_
    # Identify which centroid corresponds to which style by max feature
    style_map = {}
    used = set()
    feature_style = [0, 1, 2, 3]  # visual=0, audio=1, reading=2, kinesthetic=3
    for style_idx in feature_style:
        best_cluster = np.argmax(centroids[:, style_idx])
        style_map[best_cluster] = style_idx

    mapped_style = style_map.get(cluster, cluster % 4)

    style_names = ["Visual Learner", "Auditory Learner", "Read/Write Learner", "Kinesthetic Learner"]
    style_emojis = ["👀", "🎵", "📝", "🤸"]
    style_tips = {
        0: ["Use mind maps and diagrams", "Watch video lectures", "Color-code your notes", "Draw concept illustrations"],
        1: ["Listen to recorded lectures", "Explain topics aloud to yourself", "Join study groups", "Use text-to-speech tools"],
        2: ["Write detailed summaries", "Create flashcards", "Read textbooks thoroughly", "Practice with past papers"],
        3: ["Do hands-on experiments", "Build projects & prototypes", "Use simulations", "Take frequent practice breaks"],
    }

    confidence_scores = [round(abs(float(centroids[cluster, i] - X[0, i])), 1) for i in range(4)]
    max_conf = max(centroids[cluster]) / 10 * 100

    return {
        "style_index": mapped_style,
        "style_name": style_names[mapped_style],
        "style_emoji": style_emojis[mapped_style],
        "tips": style_tips[mapped_style],
        "confidence": round(min(max_conf, 97), 1),
        "algorithm": m["algorithm"],
    }


def predict_performance(models, student_data):
    """
    student_data: study_hours_daily, quiz_avg_score, assignments_completed,
                  attendance_rate, learning_style, previous_grade,
                  difficulty_level, topic_interest
    """
    feature_order = ["study_hours_daily", "quiz_avg_score", "assignments_completed",
                     "attendance_rate", "learning_style", "previous_grade",
                     "difficulty_level", "topic_interest"]
    X = np.array([[float(student_data[k]) for k in feature_order]])
    m = models["performance"]
    pred = int(m["model"].predict(X)[0])
    proba = m["model"].predict_proba(X)[0]

    labels = ["Struggling 😟", "Average 😐", "Good 😊", "Excellent 🌟"]
    colors = ["#ef4444", "#f97316", "#3b82f6", "#10b981"]
    suggestions = {
        0: ["Increase daily study time to at least 3 hours", "Seek tutoring or peer help", "Focus on foundational concepts", "Review assignments before submission"],
        1: ["Set specific weekly goals", "Practice with more quizzes", "Improve attendance consistency", "Challenge yourself with harder problems"],
        2: ["Explore advanced topics", "Mentor other students", "Work on time management", "Prepare for competitive exams"],
        3: ["Pursue research opportunities", "Participate in olympiads", "Teach peers to solidify knowledge", "Explore interdisciplinary connections"],
    }

    return {
        "level": pred,
        "label": labels[pred],
        "color": colors[pred],
        "confidence": round(float(max(proba)) * 100, 1),
        "probabilities": [round(float(p)*100, 1) for p in proba],
        "suggestions": suggestions[pred],
        "accuracy": m["accuracy"],
        "algorithm": m["algorithm"],
    }


def adapt_difficulty(models, quiz_data):
    """
    quiz_data: quiz_score, time_spent_per_topic, mistakes_rate,
               help_requests, completion_rate, consecutive_correct
    """
    feature_order = ["quiz_score", "time_spent_per_topic", "mistakes_rate",
                     "help_requests", "completion_rate", "consecutive_correct"]
    X = np.array([[float(quiz_data[k]) for k in feature_order]])
    m = models["difficulty"]
    pred = int(m["model"].predict(X)[0])
    proba = m["model"].predict_proba(X)[0]

    levels = ["Beginner", "Intermediate", "Advanced", "Expert"]
    emojis = ["🌱", "📈", "🔥", "🚀"]
    descriptions = {
        0: "Start with fundamentals and build confidence with guided examples.",
        1: "Ready for standard problems. Mix theory with practice exercises.",
        2: "Challenge yourself with complex problems and real-world applications.",
        3: "Tackle research-level problems, competitive challenges, and teach others.",
    }

    return {
        "level": pred,
        "label": levels[pred],
        "emoji": emojis[pred],
        "description": descriptions[pred],
        "confidence": round(float(max(proba)) * 100, 1),
        "probabilities": [round(float(p)*100, 1) for p in proba],
        "accuracy": m["accuracy"],
        "algorithm": m["algorithm"],
    }


def optimize_study_time(models, params):
    """
    params: topic_difficulty, current_proficiency, days_to_exam, target_score, learning_style
    """
    feature_order = ["topic_difficulty", "current_proficiency", "days_to_exam", "target_score", "learning_style"]
    X = np.array([[float(params[k]) for k in feature_order]])
    m = models["study_time"]
    hours = float(m["model"].predict(X)[0])
    hours = max(0.5, min(10, hours))

    # Build schedule
    total_days = int(params["days_to_exam"])
    total_hours = hours * total_days
    schedule = []
    if total_days >= 7:
        schedule = [
            {"phase": "Foundation", "days": max(1, total_days//3), "focus": "Core concepts & theory", "intensity": "Light"},
            {"phase": "Practice", "days": max(1, total_days//3), "focus": "Problem solving & exercises", "intensity": "Moderate"},
            {"phase": "Revision", "days": max(1, total_days - 2*(total_days//3)), "focus": "Weak areas & mock tests", "intensity": "Intensive"},
        ]
    else:
        schedule = [
            {"phase": "Crash Review", "days": total_days, "focus": "Key formulas, high-yield topics & past papers", "intensity": "Intensive"},
        ]

    return {
        "hours_per_day": round(hours, 1),
        "total_hours": round(total_hours, 1),
        "schedule": schedule,
        "r2_score": m["r2"],
        "algorithm": m["algorithm"],
    }


def recommend_topics(models, completed_topics, n=5):
    """
    completed_topics: list of "Subject::Topic" strings
    Returns: list of recommended topic dicts
    """
    m = models["recommender"]
    all_topics = m["topics"]
    sim = m["similarity"]

    if not completed_topics:
        # Return popular starters
        recs = []
        for subj, data in list(SUBJECTS.items())[:n]:
            recs.append({"subject": subj, "topic": data["topics"][0], "icon": data["icon"], "color": data["color"], "score": 90})
        return recs

    scores = np.zeros(len(all_topics))
    for ct in completed_topics:
        if ct in all_topics:
            idx = all_topics.index(ct)
            scores += sim[idx]

    # Mask already completed
    for ct in completed_topics:
        if ct in all_topics:
            scores[all_topics.index(ct)] = -1

    top_indices = np.argsort(scores)[::-1][:n]
    recs = []
    for idx in top_indices:
        if scores[idx] < 0: continue
        topic_str = all_topics[idx]
        subj, topic = topic_str.split("::")
        recs.append({
            "subject": subj,
            "topic": topic,
            "icon": SUBJECTS[subj]["icon"],
            "color": SUBJECTS[subj]["color"],
            "score": round(float(scores[idx]) * 10, 1),
        })
    return recs[:n]
