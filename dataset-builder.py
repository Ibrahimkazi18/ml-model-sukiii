import pandas as pd
import random

# Expanded personalities and topics
personalities = ["shy", "neutral", "outgoing"]
topics = ["movies", "tech", "sports", "music", "general", "books", "travel", "food", "fashion", "fitness", "gaming", "coding", "photography", "art", "memes"]

# More message templates (message, is_name_mentioned, is_about_you, is_addressing_you)
message_templates = [
    # Direct engagement
    ("Hey @AI_NAME, what’s your take on {topic}?", True, True, True),
    ("@AI_NAME, you were right about {topic}!", True, True, True),
    ("@AI_NAME, can you explain {topic}?", True, True, True),
    ("I miss @AI_NAME’s insights on {topic}.", True, True, True),
    ("@AI_NAME, any tips for {topic}?", True, True, True),
    ("Can @AI_NAME share thoughts on {topic} again?", True, True, True),
    ("@AI_NAME, are you free to chat about {topic}?", True, True, True),
    ("@AI_NAME, help me out with this {topic} thing.", True, True, True),
    ("@AI_NAME, you always know the best things about {topic}.", True, True, True),
    ("@AI_NAME, you mentioned something about {topic} earlier, right?", True, True, True),

    # Indirect mention
    ("That reminds me of @AI_NAME’s comment.", True, True, True),
    ("@AI_NAME had a good point about {topic}.", True, True, True),
    ("Didn’t @AI_NAME explain {topic} once?", True, True, True),
    ("I think @AI_NAME talked about {topic} yesterday.", True, True, True),

    # Group/general messages
    ("Anyone into {topic}?", False, False, False),
    ("What’s the best {topic} you’ve seen?", False, False, True),
    ("Let’s talk about {topic}!", False, False, True),
    ("Anyone want to chat about {topic}?", False, False, True),
    ("I loved that {topic} discussion!", False, False, True),
    ("Wow, {topic} is so cool!", False, False, True),
    ("I’m obsessed with {topic}!", False, False, True),
    ("{topic} is the best!", False, False, True),
    ("Who else is into {topic} lately?", False, False, True),
    ("Let’s share opinions on {topic}.", False, False, True),
    ("Can someone explain {topic}?", False, False, True),
    ("What do y’all think about {topic}?", False, False, True),
    ("Crazy thing about {topic} I just found out...", False, False, True),

    # Casual mentions
    ("That {topic} was amazing!", False, False, True),
    ("I just tried something new in {topic}.", False, False, True),
    ("Can’t believe how fun {topic} is!", False, False, True),
    ("{topic} always cheers me up.", False, False, True),
    ("Not a fan of {topic}, anyone else?", False, False, True)
]

# Expanded context templates
context_templates = [
    None,
    "@AI_NAME said {topic} is interesting.",
    "@AI_NAME gave a solid explanation on {topic}.",
    "Someone asked about {topic} earlier.",
    "@AI_NAME commented on {topic} yesterday.",
    "We were chatting about {topic} in the group.",
    "@AI_NAME had a different opinion on {topic}.",
    "It’s a hot topic lately, even @AI_NAME mentioned it."
]

# Labeling function
def label_message(is_name_mentioned, is_about_you, is_addressing_you, is_topic_known, personality, context):
    if is_name_mentioned and is_topic_known:
        return 1
    if is_name_mentioned and is_about_you:
        return 1
    if is_addressing_you and is_topic_known:
        return 1
    if context and "you were right" in context.lower() and personality != "shy":
        return 1
    return 0

# Generate dataset
data = []
for _ in range(200000):  # Keep the large dataset
    topic = random.choice(topics)
    template, is_name_mentioned, is_about_you, is_addressing_you = random.choice(message_templates)
    personality = random.choice(personalities)
    is_topic_known = random.choice([True, False]) if topic != "general" else True
    context = random.choice(context_templates)
    if context:
        context = context.format(topic=topic)
    message = template.format(topic=topic)
    
    should_reply = label_message(
        is_name_mentioned, is_about_you, is_addressing_you, is_topic_known, personality, context
    )
    
    data.append({
        "message": message,
        "is_name_mentioned": int(is_name_mentioned),
        "is_about_you": int(is_about_you),
        "is_addressing_you": int(is_addressing_you),
        "is_topic_known": int(is_topic_known),
        "personality": personality,
        "context": context,
        "should_reply": int(should_reply)
    })

# Save to CSV
df = pd.DataFrame(data)
df.to_csv("ai_companion_dataset.csv", index=False)
print("Dataset generated and saved as 'ai_companion_dataset.csv'")

# Check balance
print("\nDataset balance for is_name_mentioned=0 and is_topic_known=1:")
print(df[(df["is_name_mentioned"] == 0) & (df["is_topic_known"] == 1)]["should_reply"].value_counts())

# import pandas as pd
# df = pd.read_csv("ai_companion_dataset.csv")
# print(df[(df["is_name_mentioned"] == 0) & (df["is_topic_known"] == 1)]["should_reply"].value_counts())