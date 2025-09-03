import json
import random
from pathlib import Path

from colorama import Fore, Style, init as colorama_init
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import normalize

colorama_init(autoreset=True)

DATA_PATH = Path(__file__).parent / "intents.json"

class YAMI:
    def __init__(self, intents_path=DATA_PATH):
        with open(intents_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.intents = data["intents"]
        self.fallbacks = data.get("fallbacks", ["I didn't understand that."])
        self.threshold = float(data.get("similarity_threshold", 0.35))

        # Build a small corpus from all patterns; keep an index → (intent_idx, pattern_text)
        self.corpus = []
        self.index_map = []  # list of tuples: (intent_idx, pattern_idx)
        for i, intent in enumerate(self.intents):
            for j, patt in enumerate(intent["patterns"]):
                self.corpus.append(normalize(patt))
                self.index_map.append((i, j))

        # Vectorize patterns for similarity search
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.X = self.vectorizer.fit_transform(self.corpus)

    def reply(self, user_text: str) -> str:
        if not user_text.strip():
            return random.choice(self.fallbacks)

        q = normalize(user_text)
        q_vec = self.vectorizer.transform([q])
        sims = cosine_similarity(q_vec, self.X)[0]

        best_idx = sims.argmax()
        best_score = float(sims[best_idx])

        if best_score < self.threshold:
            return random.choice(self.fallbacks)

        intent_idx, _ = self.index_map[best_idx]
        intent = self.intents[intent_idx]
        return random.choice(intent["responses"])

def main():
    print(Fore.CYAN + "🤖 YAMI: Hello! Type 'quit' to exit.")
    bot = YAMI()

    while True:
        try:
            user = input(Fore.GREEN + "You: " + Style.RESET_ALL)
        except (EOFError, KeyboardInterrupt):
            print("\n" + Fore.CYAN + "🤖 YAMI: Bye!")
            break

        if user.strip().lower() in {"quit", "exit", "bye"}:
            print(Fore.CYAN + "🤖 YAMI: Goodbye! 👋")
            break

        response = bot.reply(user)
        print(Fore.CYAN + "🤖 YAMI: " + Style.RESET_ALL + response)

if __name__ == "__main__":
    main()
