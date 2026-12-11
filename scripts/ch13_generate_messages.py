# ch13_generate_messages.py -- the synthetic data of Chapter 13.
# Part 1 rebuilds Northstar's customer table exactly as in Chapter 4 (seed 42).
# Part 2 writes the support messages those customers sent between July 2023 and
# December 2024 (seed 2024). Each message is written from a hidden contact reason;
# the reasons depend on whether the customer later churned, and three events are
# planted: an outage on October 14, 2023 followed by a copy-paste credit-request
# campaign; a billing-system change in February 2024 that charged some customers
# twice (the new NorthPay system); and a competitor, VeloFiber, entering the market in June 2024.
# Outputs (data/): ch13_customers.csv, ch13_messages.parquet, ch13_message_reasons.csv
# Run from the repository root:  python scripts/ch13_generate_messages.py
import pathlib, re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
N = 7043

# -- customer_id --
customer_id = [f"NS-{i:05d}" for i in range(1, N + 1)]

# -- contract_type --
contract_type = rng.choice(
    ["Month-to-month", "One year", "Two year"],
    size=N, p=[0.55, 0.23, 0.22]
)

# -- tenure_months (right-skewed, capped at 36) --
tenure_months = rng.beta(1.0, 4.0, size=N) * 36
tenure_months = np.round(tenure_months).astype(int)
tenure_months = np.clip(tenure_months, 0, 36)
tenure_months = np.where(
    contract_type == "Two year",
    np.clip(tenure_months + rng.integers(2, 9, size=N), 0, 36),
    tenure_months
)
tenure_months = np.where(
    contract_type == "One year",
    np.clip(tenure_months + rng.integers(0, 5, size=N), 0, 36),
    tenure_months
)

# -- latent service tier (not exposed as a column) --
tier_base_prob = np.where(contract_type == "Month-to-month", 0.55, 0.20)
bundled = rng.random(N) > tier_base_prob

# -- monthly_charges (bimodal) --
monthly_charges = np.where(
    bundled,
    rng.normal(85, 10, size=N),
    rng.normal(20, 6, size=N),
)
monthly_charges = np.clip(monthly_charges, 18, 120).round(2)

# -- total_charges (correlated with tenure, with noise) --
noise = rng.normal(1.0, 0.03, size=N)
total_charges_num = (monthly_charges * tenure_months * noise).round(2)
total_charges_num = np.clip(total_charges_num, 0, None)
total_charges = np.where(tenure_months == 0, " ", total_charges_num.astype(str))

# -- contract_end_date --
start = pd.Timestamp("2023-07-01")
random_offsets = rng.integers(0, 365 * 2, size=N)
end_dates = start + pd.to_timedelta(random_offsets, unit="D")
contract_end_date = np.where(
    contract_type == "Month-to-month", None, end_dates.astype(str)
)

# -- payment_method --
payment_method = rng.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)",
     "Credit card (automatic)"],
    size=N, p=[0.34, 0.23, 0.22, 0.21]
)

# -- num_support_calls --
num_support_calls = rng.poisson(1.4, size=N).astype(float)
support_missing_mask = rng.random(N) < 0.04
num_support_calls[support_missing_mask] = np.nan

# -- demographic / service filler columns --
gender = rng.choice(["Male", "Female"], size=N)
senior_citizen = (rng.random(N) < 0.16).astype(int)
partner = rng.choice(["Yes", "No"], size=N, p=[0.48, 0.52])
dependents = rng.choice(["Yes", "No"], size=N, p=[0.30, 0.70])
phone_service = rng.choice(["Yes", "No"], size=N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    rng.choice(["Yes", "No"], size=N)
)
internet_service = rng.choice(["Fiber optic", "DSL", "No"], size=N,
                               p=[0.44, 0.34, 0.22])
tech_support = np.where(
    internet_service == "No", "No internet service",
    rng.choice(["Yes", "No"], size=N)
)
streaming_tv = np.where(
    internet_service == "No", "No internet service",
    rng.choice(["Yes", "No"], size=N)
)
streaming_movies = np.where(
    internet_service == "No", "No internet service",
    rng.choice(["Yes", "No"], size=N)
)
online_backup = np.where(
    internet_service == "No", "No internet service",
    rng.choice(["Yes", "No"], size=N)
)
paperless_billing = rng.choice(["Yes", "No"], size=N, p=[0.59, 0.41])

# -- churn (the outcome) --
contract_effect = np.select(
    [contract_type == "Month-to-month",
     contract_type == "One year",
     contract_type == "Two year"],
    [0.70, -0.05, -0.55]
)
tenure_effect = -0.11 * tenure_months
is_month_to_month = contract_type == "Month-to-month"
is_echeck = payment_method == "Electronic check"
payment_interaction = np.where(is_month_to_month & is_echeck, 0.85, 0.0)
charges_effect = 0.004 * (monthly_charges - monthly_charges.mean())

logit = -0.4 + contract_effect + tenure_effect + payment_interaction + charges_effect
prob_churn = 1 / (1 + np.exp(-logit))
churned = (rng.random(N) < prob_churn).astype(int)

# -- assemble dataframe --
churn = pd.DataFrame({
    "customer_id": customer_id,
    "gender": gender,
    "senior_citizen": senior_citizen,
    "partner": partner,
    "dependents": dependents,
    "tenure_months": tenure_months,
    "phone_service": phone_service,
    "multiple_lines": multiple_lines,
    "internet_service": internet_service,
    "online_backup": online_backup,
    "tech_support": tech_support,
    "streaming_tv": streaming_tv,
    "streaming_movies": streaming_movies,
    "contract_type": contract_type,
    "paperless_billing": paperless_billing,
    "payment_method": payment_method,
    "monthly_charges": monthly_charges,
    "total_charges": total_charges,
    "contract_end_date": contract_end_date,
    "num_support_calls": num_support_calls,
    "churned": churned,
})



# ===== Part 2: support messages =====
rng = np.random.default_rng(2024)
cust = churn
START, END = pd.Timestamp("2023-07-01"), pd.Timestamp("2024-12-31")

ISSUES = ["billing_error", "outage", "competitor", "price", "slow", "setup", "plan", "moving", "praise"]
P_CHURN = np.array([.22, .13, .17, .17, .11, .06, .04, .07, .03]); P_CHURN /= P_CHURN.sum()
P_STAY  = np.array([.08, .10, .04, .12, .13, .21, .18, .05, .09]); P_STAY /= P_STAY.sum()

def pick(x): return x[rng.integers(len(x))]

SYN = {  # random word swaps that add variety without changing meaning
    "internet": ["internet", "wifi", "connection", "broadband"],
    "bill": ["bill", "invoice", "statement"],
    "charged": ["charged", "billed"],
    "really": ["really", "very", "super", "so", ""],
    "a month": ["a month", "per month", "monthly", "a mo"],
    "account": ["account", "acct"],
    "please": ["please", "pls", "kindly", "please"],
    "service": ["service", "connection", "line"],
    "fix": ["fix", "sort out", "resolve", "look into"],
}
def vary(s):
    for k, opts in SYN.items():
        if k in s and rng.random() < 0.5:
            s = s.replace(k, pick(opts), 1)
    return re.sub(r"\s+", " ", s).strip()

AMT = lambda: f"${rng.integers(25, 140)}.{rng.integers(0, 100):02d}"

BANK = {
 "billing_error": [
  "You charged me {a} twice, I want my money back.",
  "Both payments went through and I only owe one.",
  "Two identical Northstar payments on my bank statement this month.",
  "Since the switch to NorthPay I was charged double.",
  "My bank called me about a suspicious duplicate payment to you.",
  "I was charged twice this month, {a} on the 3rd and again {a} on the 5th.",
  "My autopay went through twice after you moved to NorthPay.",
  "NorthPay shows a duplicate payment of {a}.",
  "There is a double payment on my card for {a}.",
  "NorthPay took my payment twice and my bank flagged it.",
  "I see two payments of {a} but I only have one account.",
  "NorthPay took the money twice and now my checking account is overdrawn.",
  "I need a refund for the duplicate payment.",
  "The amount in NorthPay doesn't match what was taken from my bank.",
  "I already called about the double payment and nobody fixed it.",
  "After the NorthPay update the autopay ran twice in the same week.",
  "Got charged two times for February.",
  "The autopay ran two times, please reverse one of them.",
  "Ever since NorthPay went live my payments are all wrong.",
  "My credit card shows the same Northstar payment twice.",
  "I was told the duplicate payment would be refunded in 5 days and it's been three weeks.",
  "The overdraft fee from my bank is your fault, you took {a} twice.",
  "Why does NorthPay say I owe {a} when I already paid?"],
 "outage": [
  "Internet has been out all day in our neighborhood.",
  "No bars at all inside the house anymore.",
  "The service drops every time it rains.",
  "Is there an outage in zip code {z}?",
  "My service has been down since {d}.",
  "Calls keep dropping every few minutes, I can't finish a conversation.",
  "No signal at home for three days now.",
  "The internet goes out every night around 9pm.",
  "There was an outage in my area and I lost service for most of the week.",
  "My phone shows no service even downtown.",
  "The connection keeps cutting out and I work from home.",
  "I had no internet for two days and nobody told us why.",
  "dropped calls all the time since last week",
  "I want a credit for the days without service.",
  "The modem lights are red and nothing works.",
  "We lost the internet again this morning.",
  "Every storm the service goes down for hours.",
  "My calls go straight to voicemail even when I have bars.",
  "Your outage map says everything is fine but I have no connection.",
  "Third outage this month."],
 "competitor": [
  "velo fiber is cheaper and faster, convince me to stay.",
  "My coworker has VeloFibre and loves it.",
  "VeloFiber offered me {p} a month for a year, what can you do?",
  "VeloFiber is offering me gigabit for {p} a month.",
  "A VeloFiber rep came by the house and their price is much lower than yours.",
  "My neighbor switched to VeloFiber and pays half of what I pay.",
  "Can you match the VeloFiber offer? They are at {p} with no contract.",
  "I got a mailer from VeloFiber with a much better deal.",
  "VeloFiber just installed fiber on my street.",
  "Why should I stay when VeloFiber gives the first six months free?",
  "Is there any promotion to compete with Velo Fiber?",
  "Velofiber quoted me {p} for faster internet.",
  "Everyone in my building is moving to VeloFiber.",
  "The VeloFiber plan includes the router for free, does yours?",
  "Give me a reason not to switch to VeloFiber.",
  "VeloFiber says they can install next week."],
 "price": [
  "The bill keeps creeping up every few months.",
  "I was promised {a} and now I pay {a2}.",
  "Too expensive for a basic plan.",
  "My bill went up from {a} to {a2} without any notice.",
  "The promotional rate ended and now my bill is too high.",
  "Why did my monthly charge increase again?",
  "I'm paying {a2} a month for the same service I had at {a}.",
  "The new price is not acceptable for what I get.",
  "Your fees keep going up every year.",
  "I can't afford this bill anymore.",
  "There are extra fees on my bill I never agreed to.",
  "What is this equipment fee on my statement?",
  "Is there a cheaper plan? This is too expensive.",
  "My discount disappeared from this month's bill.",
  "The price you quoted when I signed up was lower.",
  "Can you explain the regulatory recovery fee?",
  "Prices keep going up but the service is the same."],
 "slow": [
  "Wifi barely works in the bedroom.",
  "Zoom keeps freezing during my classes.",
  "Everything loads slowly since last week.",
  "My internet is really slow in the evenings.",
  "Streaming keeps buffering even though I pay for the fast plan.",
  "Speed tests show 15 Mbps and I'm paying for 300.",
  "The wifi is slow upstairs, is there anything you can do?",
  "Video calls freeze all the time.",
  "Downloads take forever lately.",
  "It feels like my speed is being throttled after a few hours.",
  "Gaming is impossible with this lag.",
  "Netflix keeps dropping to low quality.",
  "Upload speed is terrible, I can't send files for work.",
  "Pages take ages to load on every device.",
  "The speed is fine in the morning but awful at night."],
 "setup": [
  "How do I connect a second router as a mesh?",
  "The app keeps asking me to verify my email.",
  "Can you resend the activation code?",
  "How do I change my wifi password?",
  "The new router arrived, how do I set it up?",
  "I need help connecting my smart TV to the network.",
  "Can a technician come to install the modem?",
  "The installation appointment is on {d}, can I move it to the afternoon?",
  "Which cable goes into the router?",
  "How do I set up voicemail on the new line?",
  "I forgot my password and can't log in to the app.",
  "How do I activate the new SIM card?",
  "The printer won't connect to the new network.",
  "Where can I find my account number?",
  "Can I return the old modem at a store?",
  "How do I turn on parental controls?"],
 "plan": [
  "Is there a discount if I add a mobile line?",
  "Thinking of adding the premium movie channels.",
  "I'd like to add a line for my daughter.",
  "Can I upgrade to the 500 Mbps plan?",
  "I want to add the streaming package to my account.",
  "What would it cost to add TV to my plan?",
  "Can I switch to paperless billing?",
  "I'm interested in the family bundle.",
  "Please add international calling to my plan.",
  "Can I get a second set-top box?",
  "Do you have a plan with more data?",
  "I'd like to bundle my phone and internet.",
  "Can I add the sports channels for the season?",
  "We need a faster plan now that the kids are home."],
 "moving": [
  "I'm moving to a new apartment on {d}, can I transfer my service?",
  "We are relocating out of state next month.",
  "Do you offer service at my new address?",
  "I need to move my internet to a new house.",
  "I'm moving in with my partner and we'll only need one account.",
  "We're moving abroad, how do I close the account?",
  "Can the technician install at my new place on {d}?",
  "Our new building is not in your coverage area."],
 "praise": [
  "Just wanted to say the technician was great.",
  "Thanks for fixing the problem so quickly.",
  "Your agent Maria was very helpful yesterday.",
  "The new router works perfectly, thank you.",
  "Service has been great since the upgrade.",
  "Thank you for the quick reply last week.",
  "Happy with the new plan so far."],
}
OPEN = ["Hi,", "Hello,", "Hi there,", "Good morning,", "Good afternoon,", "Hello Northstar,",
        "To whom it may concern,", "Hey,", "Dear support team,", "Hi support,", "", "", "", ""]
CLOSE = ["Thanks.", "Thank you.", "Please advise.", "Regards", "Thanks in advance", "Please fix this.",
         "Waiting for your answer.", "Appreciate the help.", "Let me know.", "Call me back please.",
         "", "", ""]
CONTEXT = ["I've been a customer for {y} years.", "This is my second message about this.",
           "I'm writing from my phone because the internet is down.", "My account is under my wife's name.",
           "I tried restarting everything already.", "I called yesterday and waited 40 minutes.",
           "I have a small business at home.", "We have three kids streaming at the same time.",
           "I'm on the {plan} plan.", "My father is a senior and needs the phone working."]
THREAT = ["If this isn't fixed I'm going to cancel.", "I'm thinking about switching providers.",
          "I want to cancel my service.", "I'm ready to cancel.",
          "Honestly considering leaving Northstar.", "How do I cancel my contract?",
          "I'm done, please close my account.", "Seriously thinking of switching."]
EMO = ["This is very frustrating.", "I'm really disappointed.", "Not happy at all.", "Unbelievable.",
       "This is ridiculous.", "Please help.", "No problem otherwise.", "Not bad overall but this needs fixing.",
       "Thanks for your patience.", "I appreciate your help with this."]
EMO_POS = ["Thanks for your patience.", "I appreciate your help with this.", "No rush.",
           "Have a great day.", "Thanks so much."]
CAMPAIGN = ("I am writing to formally request a service credit for the network outage of October 14. "
            "As a paying customer I expect to be compensated for the days without service. "
            "Please apply the credit to my next bill and confirm in writing.")

def date_for(issue):
    if issue == "billing_error":
        return pd.Timestamp("2024-02-05") + pd.Timedelta(days=int(rng.integers(0, 75)))
    if issue == "competitor":
        return pd.Timestamp("2024-06-01") + pd.Timedelta(days=int(rng.integers(0, 210)))
    if issue == "outage" and rng.random() < 0.35:
        return pd.Timestamp("2023-10-14") + pd.Timedelta(days=int(rng.integers(0, 21)))
    return START + pd.Timedelta(days=int(rng.integers(0, (END - START).days - 5)))

def fill(s, d):
    return s.format(a=AMT(), a2=AMT(), p=f"${rng.integers(35, 60)}", y=rng.integers(2, 15), z=rng.integers(77001, 77099),
                    plan=pick(["basic", "300 Mbps", "family", "unlimited", "gigabit"]),
                    d=d.strftime(pick(["%B %d", "%b %d", "%m/%d"])))

def style(t):
    r = rng.random()
    if r < 0.20: t = t.lower()
    elif r < 0.24: t = t.upper() if len(t) < 120 else t
    if rng.random() < 0.15: t = t.replace("'", "")
    if rng.random() < 0.10: t = t.replace(". ", " ").rstrip(".")
    if rng.random() < 0.06: t = t.replace(" you ", " u ").replace(" your ", " ur ")
    return t

FRAMES = ["{s}"] * 8 + ["Also, {l}", "And {l}", "On top of that, {l}"]
def frame(t):
    f = pick(FRAMES)
    low = t[0].lower() + t[1:] if (t and len(t) > 1 and t[1].islower()) else t
    return f.format(s=t, l=low)

def typos(t):
    w = t.split(" ")
    for i in range(len(w)):
        if len(w[i]) > 4 and rng.random() < 0.012:
            j = int(rng.integers(1, len(w[i]) - 2)); w[i] = w[i][:j] + w[i][j+1] + w[i][j] + w[i][j+2:]
    return " ".join(w)

def chat(issue, churner, d):
    t = vary(fill(pick(BANK[issue]), d))
    if issue != "praise" and rng.random() < (0.30 if churner else 0.05): t += " " + pick(THREAT)
    return typos(t.lower().rstrip("."))

def message(issue, churner, d, followup=False):
    parts = [pick(OPEN)]
    if followup:
        parts.append(pick(["Following up on my last message.", "Still not resolved.",
                           "Writing again about this.", "Any update?", "No one has answered me yet."]))
    if rng.random() < 0.35: parts.append(fill(pick(CONTEXT), d))
    k = int(rng.choice([1, 2, 2, 3, 3, 4]))
    sents = rng.choice(BANK[issue], size=min(k, len(BANK[issue])), replace=False)
    body = [vary(fill(s, d)) if i == 0 else frame(vary(fill(s, d))) for i, s in enumerate(sents)]
    if rng.random() < 0.25:
        other = pick(ISSUES)
        in_window = not ((other == "billing_error" and not pd.Timestamp("2024-02-05") <= d <= pd.Timestamp("2024-04-30"))
                         or (other == "competitor" and d < pd.Timestamp("2024-06-01")))
        if other != issue and in_window:
            body.insert(int(rng.integers(0, len(body) + 1)), vary(fill(pick(BANK[other]), d)))
    parts += body
    if issue != "praise" and rng.random() < (0.40 if churner else 0.08):
        parts.append(pick(THREAT))
    if rng.random() < 0.4:
        parts.append(pick(EMO_POS if issue in ("praise", "setup", "plan", "moving") else EMO))
    parts.append(pick(CLOSE))
    return typos(style(" ".join(p for p in parts if p)))

rows = []
for c in cust.itertuples():
    calls = 0 if np.isnan(c.num_support_calls) else int(c.num_support_calls)
    n = min(calls, 3)
    if n == 0: continue
    p = P_CHURN if c.churned else P_STAY
    issue = ISSUES[rng.choice(len(ISSUES), p=p)]
    if issue == "billing_error" and c.payment_method not in ("Bank transfer (automatic)", "Credit card (automatic)") and rng.random() < 0.4:
        issue = "price"
    if issue == "competitor" and c.internet_service == "No":
        issue = "price"
    d = date_for(issue)
    for j in range(n):
        same = (j == 0 or rng.random() < 0.6)
        iss = issue if same else ISSUES[rng.choice(len(ISSUES), p=p)]
        dj = min(d + pd.Timedelta(days=int(rng.integers(3, 25)) * j), END) if same else date_for(iss)
        ch = pick(["email", "email", "web form", "chat"])
        txt = chat(iss, c.churned, dj) if ch == "chat" else message(iss, c.churned, dj, followup=(j > 0 and same))
        rows.append(dict(customer_id=c.customer_id, date=dj.date(), channel=ch, issue=iss, text=txt))
ids = cust.loc[cust.num_support_calls.fillna(0) > 0, "customer_id"].sample(140, random_state=7).tolist()
for cid in ids:
    t = CAMPAIGN
    if rng.random() < 0.3: t = t.replace("October 14", "Oct. 14th")
    if rng.random() < 0.3: t = pick(["Hello,", "Dear Northstar,", "To whom it may concern,"]) + " " + t
    if rng.random() < 0.2: t = t + " " + pick(["Account holder since 2015.", "Thank you.", "Regards"])
    rows.append(dict(customer_id=cid, date=(pd.Timestamp("2023-10-18") + pd.Timedelta(days=int(rng.integers(0, 21)))).date(),
                     channel=pick(["email", "web form"]), issue="campaign", text=t))
msgs = pd.DataFrame(rows).sort_values(["date", "customer_id"]).reset_index(drop=True)
msgs.insert(0, "message_id", [f"M{i:05d}" for i in range(1, len(msgs) + 1)])
msgs["date"] = pd.to_datetime(msgs["date"])

OUT = pathlib.Path("data"); OUT.mkdir(exist_ok=True)
churn.to_csv(OUT / "ch13_customers.csv", index=False)
msgs[["message_id", "customer_id", "date", "channel", "text"]].to_parquet(OUT / "ch13_messages.parquet", index=False)
msgs[["message_id", "issue"]].rename(columns={"issue": "reason"}).to_csv(OUT / "ch13_message_reasons.csv", index=False)
print("customers:", churn.shape, " messages:", msgs.shape, " customers who wrote:", msgs.customer_id.nunique())

