# 🚀 LearnAI Deployment Guide

## Option 1 — GitHub Pages (Free, Instant, Recommended)

This is the easiest way to share your site with everyone.

### Steps:

1. **Create a GitHub account** at github.com (if you don't have one)

2. **Create a new repository**
   - Click "New repository"
   - Name it `learnai` (or anything you like)
   - Set to **Public**
   - Click "Create repository"

3. **Upload your files**
   ```bash
   git clone https://github.com/YOUR_USERNAME/learnai.git
   cd learnai
   
   # Copy the main HTML to root so GitHub Pages finds it
   cp frontend/index.html index.html
   
   # Add all files
   git add .
   git commit -m "🎓 Initial LearnAI deploy"
   git push origin main
   ```

4. **Enable GitHub Pages**
   - Go to your repo on GitHub
   - Click **Settings** tab
   - Click **Pages** in the left sidebar
   - Under "Source" → select **main** branch → select **/ (root)** folder
   - Click **Save**
   - Wait ~60 seconds

5. **Your site is live at:**
   ```
   https://YOUR_USERNAME.github.io/learnai
   ```

---

## Option 2 — Netlify (Free, Drag & Drop)

1. Go to [netlify.com](https://netlify.com) and sign up (free)
2. Drag and drop the `frontend/index.html` file onto their dashboard
3. Your site is instantly live with a URL like `https://random-name.netlify.app`
4. You can add a custom domain in settings

---

## Option 3 — Vercel (Free)

1. Go to [vercel.com](https://vercel.com) and sign up with GitHub
2. Click "New Project" → import your GitHub repo
3. Vercel auto-detects it and deploys instantly
4. Live at `https://learnai.vercel.app`

---

## Option 4 — Run Backend Locally

If you want the real Python ML backend:

```bash
cd backend
pip install -r requirements.txt
python app.py
# Open http://localhost:5001
```

---

## 💡 Tips

- The **frontend/index.html** works completely standalone — no server needed
- All student data saves in the browser (localStorage) — works offline too
- To share with friends: just send them the GitHub Pages URL
- To update the site: edit files, `git add . && git commit -m "update" && git push`
