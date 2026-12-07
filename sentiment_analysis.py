import dotenv
from openai import OpenAI
import os
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline('zero-shot-classification', 'typeform/distilbert-base-uncased-mnli'
                                   )
        self.messages = [{
            "role": "system",
            "content":  'Classify the content of the text as positive, negative, or neutral.'
        },
            {
            "role": "user",
            "content": "I love this product! It's amazing."
        },
            {
            "role": "assistant",
            "content": "sentiment: Positive"
        },
            {
            "role": "user",
            "content": "This is the worst experience I've ever had."
        },
            {
            "role": "assistant",
            "content": "sentiment: Negative"
        },
            {
            "role": "user",
            "content": "The weather is okay today."
        },
            {
            "role": "assistant",
            "content": "sentiment: Neutral"
        }

        ]

    def sentiment_analysis(self, text):
        labels = ['sports', 'economy', 'food']
        result = self.classifier(text, candidate_labels=labels)
        return result


def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis(
        "The stock market is performing well.")
    print(sentiment)


if __name__ == "__main__":
    main()
