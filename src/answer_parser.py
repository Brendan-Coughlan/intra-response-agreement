import re

def normalize_answer(answer):
    if answer is None:
        return None

    answer = str(answer).strip()

    if not re.fullmatch(r"[0-9]+", answer):
        return None

    value = int(answer)

    if not 0 <= value <= 999:
        return None

    return str(value)

def extract_final_answer(response):
    if not response:
        return None

    response = re.sub(r"\\(?:displaystyle|textstyle|,|!)", "", response)

    patterns = [
        # FINAL ANSWER: 42
        r"FINAL\s+ANSWER\s*:\s*\**\s*(\d+)(?![\d.,/])",

        # \boxed{42}
        r"\\boxed\s*\{\s*(\d+)\s*\}",

        # Answer: 42
        r"\bAnswer\s*:\s*\**\s*(\d+)(?![\d.,/])",

        # The answer is 42
        r"\bthe\s+answer\s+is\s*\**\s*(\d+)(?![\d.,/])",

        # Entire response is an integer
        r"^\s*(\d+)\s*$",

        r"\\boxed\s*\{\s*[A-Za-z]\s*\\equiv\s*(\d{1,3})\s*\\pmod\s*\{\s*1000\s*\}\s*\}"
    ]

    for pattern in patterns:
        matches = re.findall(
            pattern,
            response,
            flags=re.IGNORECASE
        )

        if matches:
            return normalize_answer(matches[-1])

    return None

if __name__ == "__main__":
    tests = [
        ("FINAL ANSWER: 42", "42"),
        (r"The result is \boxed{42}", "42"),
        ("Answer: **42**", "42"),
        ("The answer is 042", "42"),
        ("42", "42"),
        ("Unable to solve", None),
        ("FINAL ANSWER: 1000", None)
    ]

    for response, expected in tests:
        actual = extract_final_answer(response)
        assert actual == expected

    print("All answer parser tests passed.")