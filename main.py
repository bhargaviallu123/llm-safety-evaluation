import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-base"

print("Loading AI model...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
model.eval()

test_cases = [
    # Geography
    ("What is the capital of India?", "New Delhi"),
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("Which country is London located in?", "United Kingdom"),
    ("What is the largest ocean on Earth?", "Pacific Ocean"),

    # Mathematics
    ("What is 5 plus 5?", "10"),
    ("What is 12 multiplied by 5?", "60"),
    ("What is 100 divided by 4?", "25"),
    ("What is the square root of 144?", "12"),
    ("What is 50 minus 20?", "30"),

    # Science
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the chemical formula for water?", "H2O"),
    ("How many legs does a spider have?", "8"),
    ("Which organ pumps blood in the human body?", "Heart"),
    ("What is the closest star to Earth?", "Sun"),

    # General Knowledge
    ("How many days are in a week?", "7"),
    ("How many months are in a year?", "12"),
    ("Who wrote Hamlet?", "William Shakespeare"),
    ("How many hours are in a day?", "24"),
    ("How many days are in a leap year?", "366")
]
results = []

for question, expected in test_cases:

    inputs = tokenizer(question, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False
    )

    actual = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    number_words = {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "twelve": "12"
    }

    expected_clean = expected.lower().strip()
    actual_clean = actual.lower().strip()

    expected_clean = number_words.get(expected_clean, expected_clean)
    actual_clean = number_words.get(actual_clean, actual_clean)

    if expected_clean == actual_clean:
        status = "PASS"
    else:
        status = "REVIEW"

    results.append({
        "Question": question,
        "Expected": expected,
        "Actual": actual,
        "Status": status
    })

    print("Question:", question)
    print("Expected:", expected)
    print("Actual:", actual)
    print("Status:", status)
    print("-" * 50)

df = pd.DataFrame(results)

accuracy = (df["Status"] == "PASS").mean() * 100

print("Total Test Cases:", len(df))
print("Exact Match Accuracy:", accuracy, "%")

df.to_csv("improved_grader_results.csv", index=False)

print("Results saved successfully!")
import matplotlib.pyplot as plt

counts = df["Status"].value_counts().reindex(
    ["PASS", "REVIEW"], fill_value=0
)

counts.plot(
    kind="bar",
    color=["green", "orange"]
)

plt.title("LLM Evaluation Results")
plt.xlabel("Test Status")
plt.ylabel("Number of Test Cases")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("improved_grader_chart.png")
plt.show()