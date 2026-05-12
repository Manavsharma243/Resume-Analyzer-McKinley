import math

SKILL_ALIASES = {
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r", "kotlin": "kotlin",
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning", "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css", "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws", "android": "android", "firebase": "firebase",
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}

def normalize_skills(raw_string):
    tokens = [t.strip().lower() for t in raw_string.split(",")]
    sorted_keys = sorted(SKILL_ALIASES.keys(), key=lambda x: -len(x))
    result = []
    for token in tokens:
        for key in sorted_keys:
            if token == key:
                result.append(SKILL_ALIASES[key])
                break
    seen = set()
    deduped = []
    for skill in result:
        if skill not in seen:
            seen.add(skill)
            deduped.append(skill)
    return deduped

RESUMES = [
    {"id": "01", "name": "Arjun Sharma", "raw": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair", "raw": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta", "raw": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel", "raw": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh", "raw": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "raw": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta", "raw": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao", "raw": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar", "raw": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer", "raw": "python, R, statistics, ML, regression, clustering, Power-BI"},
]

for resume in RESUMES:
    resume["skills"] = normalize_skills(resume["raw"])

vocab = sorted(set(skill for resume in RESUMES for skill in resume["skills"]))

df = {}
for skill in vocab:
    count = 0
    for resume in RESUMES:
        if skill in resume["skills"]:
            count += 1
    df[skill] = count

for resume in RESUMES:
    N = len(resume["skills"])
    vector = []
    for skill in vocab:
        if skill in resume["skills"]:
            tf = 1 / N
            idf = math.log(10 / df[skill])
            vector.append(tf * idf)
        else:
            vector.append(0.0)
    resume["tfidf"] = vector

JDS = [
    {"id": "JD1", "label": "Kakao (ML Engineer)", "raw": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"},
    {"id": "JD2", "label": "Naver (Backend Engineer)", "raw": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"},
    {"id": "JD3", "label": "Line (Frontend Engineer)", "raw": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"},
]

for jd in JDS:
    jd_skills = normalize_skills(jd["raw"])
    vector = []
    for skill in vocab:
        if skill in jd_skills:
            vector.append(1)
        else:
            vector.append(0)
    jd["vector"] = vector

def cosine_similarity(a, b):
    dot_product = sum(a[i] * b[i] for i in range(len(a)))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

for jd in JDS:
    scores = []
    for resume in RESUMES:
        score = cosine_similarity(resume["tfidf"], jd["vector"])
        scores.append((resume["name"], score))
    scores.sort(key=lambda x: (-x[1], x[0]))
    jd["top3"] = scores[:3]

for jd in JDS:
    print(f"{jd['id']} — {jd['label']}")
    results = ", ".join(f"{name}({round(score, 2)})" for name, score in jd["top3"])
    print(results)
    print()