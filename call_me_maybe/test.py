prompt = "What is the sum of 2 and 3?"

lst = []
i = 0
while i < len(prompt) - 1:
    if prompt[i].isdigit:
        lst.append(str(prompt[i]))
    i += 1