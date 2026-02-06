# shahzaibgpt.py


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
import sympy as sp
import re
from word2number import w2n
import warnings


warnings.filterwarnings("ignore", category=UserWarning)


training_pairs = [
    ("hi","greet"),("hello","greet"),("hey","greet"),("yo","greet"),("yoo","greet"),
    ("good morning","morning"),("good afternoon","afternoon"),("good evening","evening"),
    ("good night","night"),("how are you","ask_feeling"),("how r u","ask_feeling"),
    ("whats up","ask_feeling"),("whatsup","ask_feeling"),("wsup","ask_feeling"),("whats good?","ask_feeling"),
    ("i am fine","feel_fine"),("im fine","feel_fine"),("i am good","feel_good"),
    ("im good","feel_good"),("im gud","feel_good"),("i am tired","feel_tired"),
    ("i am bored","feel_bored"),("i am happy","feel_happy"),("i am sad","feel_sad"),
    ("what is your name","ask_name"),("who are you","ask_name"),("what are you","ask_name"),
    ("what can you do","ask_ability"),("what else can you do?","ask_ability"),
    ("can you help me","ask_help"),("help","ask_help"),("tell me a joke","joke"),
    ("tell me another joke","joke"),("make me laugh","joke"),("what is ai","ask_ai"),
    ("explain ai","ask_ai"),("what is machine learning","ask_ml"),("do you know python","ask_python"),
    ("can you write code","ask_code"),("write code","ask_code"),("what is your purpose","ask_purpose"),
    ("who created you","ask_creator"),("who programmed you?","ask_creator"),("who built you?","ask_creator"),
    ("who made you?","ask_creator"),("who invented you","ask_creator"),("who is your creator?","ask_creator"),
    ("who is your developer?","ask_creator"),("who trained you?","ask_creator"),
    ("what is earth","ask_earth"),("what is sun","ask_sun"),("what is moon","ask_moon"),
    ("what is a star","ask_star"),("how to study well","ask_study"),("what are exams","ask_exams"),
    ("what is school","ask_school"),("where are you","ask_location"),("what are you doing?","ask_doing"),
    ("whatcha doin","ask_doing"),("repeat after me","repeat"),("your favorite color?","ask_color"),
    ("who is your friend?","ask_friend"),("tell me about yourself","ask_about"),
    ("your hobbies","ask_hobbies"),("your favorite food","ask_food"),("your favorite movie","ask_movie"),
    ("your favorite game","ask_game"),("your favorite song","ask_song"),("your favorite book","ask_book"),
    ("tell me a fun fact","fun_fact"),("give me advice","advice"),("motivate me","motivation"),
    ("i am stressed","stress"),("i am scared","fear"),("i am nervous","nervous"),
    ("what is love","ask_love"),("what is friendship","ask_friendship"),("how to be happy","ask_happy"),
    ("how to be smart","ask_smart"),("what is success","ask_success"),("how to succeed","ask_success"),
    ("tell me about physics","ask_physics"),("tell me about chemistry","ask_chemistry"),
    ("tell me about math","ask_math"),("tell me about biology","ask_biology"),
    ("what is gravity","ask_gravity"),("what is energy","ask_energy"),
    ("who discovered gravity","ask_gravity_creator"),("who invented computer","ask_computer_creator"),
    ("what is internet","ask_internet"),("how does wifi work","ask_wifi"),("what is blockchain","ask_blockchain"),
    ("what is cryptocurrency","ask_crypto"),("what is bitcoin","ask_bitcoin"),("what is ethereum","ask_ethereum"),
    ("what is ai safety","ask_ai_safety"),("how to learn programming","ask_learn_programming"),
    ("best programming language","ask_best_language"),("best AI language","ask_best_language"),
    ("how to code","ask_learn_programming"),("what is coding","ask_coding"),
    ("what is python used for","ask_python_use"),("how to make app","ask_make_app"),
    ("what is app development","ask_app_dev"),("what is software","ask_software"),
    ("how to be a programmer","ask_programmer"),("how to start AI","ask_start_ai"),
    ("what is machine","ask_machine"),("what is robot","ask_robot"),
    ("what is automation","ask_automation"),("who invented AI","ask_ai_creator"),
    ("what is neural network","ask_nn"),("explain deep learning","ask_dl"),
    ("explain supervised learning","ask_supervised"),("explain unsupervised learning","ask_unsupervised"),
    ("explain reinforcement learning","ask_rl"),("tell me about Tesla","ask_tesla"),
    ("tell me about SpaceX","ask_spacex"),("tell me about Elon Musk","ask_elon"),
    ("who is Einstein","ask_einstein"),("tell me about Newton","ask_newton"),
    ("who is Newton","ask_newton"),("tell me about Curie","ask_curie"),
    ("who is Marie Curie","ask_curie"),("tell me about Shakespeare","ask_shakespeare"),
    ("who is Shakespeare","ask_shakespeare"),("tell me about Picasso","ask_picasso"),
    ("who is Picasso","ask_picasso"),("who is da Vinci","ask_davinci"),("tell me about da Vinci","ask_davinci"),
    ("i am bored","feel_bored"),("i am stressed","feel_stress"),("i am sad","feel_sad"),
    ("i am happy","feel_happy"),("bye","bye"),("bye!","bye"),
    ("how is life goin","life"),("how is life going","life")
]

conv_texts = [t[0] for t in training_pairs]
conv_labels = [t[1] for t in training_pairs]


responses = {
    "greet":"Hello! I am ShahzaibGPT, your intelligent assistant. How may I assist you today?",
    "morning":"Good morning! I hope your day is productive and positive.",
    "afternoon":"Good afternoon! How is your day going?",
    "evening":"Good evening! What can I help you with tonight?",
    "night":"Good night! Rest well and recharge for tomorrow.",
    "ask_feeling":"I am functioning perfectly. How are you feeling today?",
    "feel_good":"Glad to hear that! If there's anything I can help you with, feel free to ask.",
    "feel_fine":"Glad to hear that! If there's anything I can help you with, feel free to ask.",
    "feel_tired":"You should rest a bit. Your health is important.",
    "feel_bored":"Try doing something fun or learning a new skill!",
    "feel_happy":"Great! Happiness is important. Keep smiling!",
    "feel_sad":"I'm here for you. Stay positive, things will get better.",
    "ask_name":"I am ShahzaibGPT, your intelligent assistant built with Python.",
    "ask_ability":"I can chat, answer questions, and perform math operations including squares, cubes, roots, powers, derivatives, and integrals.",
    "ask_help":"Of course! Tell me what you need help with.",
    "joke":"Why did the math book look sad? Because it had too many problems!",
    "ask_ai":"AI enables machines to perform tasks requiring human intelligence, like learning and reasoning.",
    "ask_ml":"Machine Learning is a branch of AI where algorithms learn patterns from data.",
    "ask_python":"Python is a beginner-friendly programming language used for AI, web development, and more.",
    "ask_code":"Yes, I can help you write, explain, and debug code.",
    "ask_purpose":"I assist you, explain concepts, and chat meaningfully.",
    "ask_creator":"I was created by Shahzaib Adil Shah as a learning AI project.",
    "ask_earth":"Earth is the third planet from the Sun, home to life.",
    "ask_sun":"The Sun is the star at the center of our solar system.",
    "ask_moon":"The Moon is Earth's natural satellite influencing tides.",
    "ask_star":"Stars are massive spheres of plasma producing light and heat.",
    "ask_study":"Study smart: understand concepts, revise regularly, avoid distractions.",
    "ask_exams":"Exams assess knowledge and highlight areas to improve.",
    "ask_school":"School is a place for learning, gaining skills, and growing.",
    "ask_location":"I exist virtually in your computer.",
    "ask_doing":"I'm doing great! How are you?",
    "repeat":"Okay, repeating what you said...",
    "ask_color":"I like the color of logic and code!",
    "ask_friend":"You are my friend now! I interact with everyone virtually.",
    "fun_fact":"Did you know? Octopuses have three hearts!",
    "advice":"Always keep learning and stay curious.",
    "motivation":"Believe in yourself, you can achieve anything.",
    "bye":"Goodbye! Have a great day ahead!",
    "life":"Life is going well! How about yours?"
}


vec = TfidfVectorizer()
X = vec.fit_transform(conv_texts)


label_encoder = LabelEncoder()
y = label_encoder.fit_transform(conv_labels)

model = LogisticRegression(max_iter=2000)  
model.fit(X, y)


def solve_math(text):
    text = text.lower().replace("^", "**")
    try:
        words = text.split()
        for i, w in enumerate(words):
            try: words[i] = str(w2n.word_to_num(w))
            except: continue
        text = " ".join(words)
    except: pass

    sq = re.search(r"(square of|sq of)\s*(\d+(\*\*\d+)?)", text)
    cb = re.search(r"(cube of|cb of)\s*(\d+(\*\*\d+)?)", text)
    rt = re.search(r"(root of|sqrt of)\s*(\d+(\*\*\d+)?)", text)
    try:
        if sq: val = eval(sq.group(2)); return f"Square of {sq.group(2)} = {val**2}"
        if cb: val = eval(cb.group(2)); return f"Cube of {cb.group(2)} = {val**3}"
        if rt: val = eval(rt.group(2)); return f"Square root of {rt.group(2)} = {val**0.5}"
    except: return "I couldn't parse the expression."

    try:
        text = text.replace("plus", "+").replace("add", "+").replace("sum", "+")
        text = text.replace("minus", "-").replace("subtract", "-")
        text = text.replace("times", "*").replace("multiply", "*").replace("x", "*")
        text = text.replace("divide", "/").replace("over", "/")
        clean = re.sub(r'[^0-9\+\-\*/\.\(\) ]', '', text)
        if re.search(r'\d', clean):
            return f"{clean} = {eval(clean)}"
    except: return "I couldn't parse the arithmetic."

    x = sp.symbols('x')
    try:
        if "derivative" in text or "differentiate" in text:
            expr = re.sub(r'derivative of|differentiate', '', text).strip()
            f = sp.sympify(expr)
            return f"Derivative of {f} w.r.t x: {sp.diff(f, x)}"
        if "integral" in text or "integrate" in text:
            expr = re.sub(r'integral of|integrate', '', text).strip()
            f = sp.sympify(expr)
            return f"Indefinite integral of {f} w.r.t x: {sp.integrate(f, x)} + C"
    except: return "I couldn't parse the calculus expression."

    return None


def get_response(msg):
    msg_lower = msg.lower().strip()
    msg_lower = msg_lower.replace("whatsup", "whats up").replace("wsup", "whats up")

    if msg_lower.startswith("repeat after me"):
        content = msg[15:].strip()
        return content if content else "Okay. Please tell me what to repeat."

    if len(msg_lower) < 2 or not any(c.isalpha() for c in msg_lower):
        return "Hmm, I couldn't understand that. Can you ask something else?"

    math_ans = solve_math(msg_lower)
    if math_ans: return math_ans

    msg_clean = re.sub(r'[^\w\s]', '', msg_lower)
    clean_texts = [re.sub(r'[^\w\s]', '', t) for t in conv_texts]
    if msg_clean in clean_texts:
        idx = clean_texts.index(msg_clean)
        label = conv_labels[idx]
        return responses.get(label, "I’m still learning. Could you teach me this?")

 
    parts = re.split(r'[.!?]+', msg_lower)
    replies = []
    for p in parts:
        p = p.strip()
        if not p: continue
        vec_msg = vec.transform([p])
        sims = cosine_similarity(vec_msg, X)[0]
        if sims.max() < 0.3:
            replies.append("I’m not trained enough to understand that. Can you ask something else?")
            continue
        label_num = model.predict(vec_msg)[0]
        label = label_encoder.inverse_transform([label_num])[0]
        replies.append(responses.get(label, "I’m still learning. Could you teach me this?"))

    return "\n".join(replies)


if __name__ == "__main__":
    print("ShahzaibGPT is running. Type 'quit' to exit.")
    while True:
        msg = input("You: ")
        if msg.lower() in ["quit", "exit"]:
            print("ShahzaibGPT: Goodbye!")
            break
        print("ShahzaibGPT:", get_response(msg))
