"""Original, fictional messages for a reproducible teaching benchmark.

Each family is held together during splitting. No real mailbox/messages, URLs,
account details or external corpus is embedded. The different variants support
a group-disjoint test, not a real-world accuracy claim.
"""
from __future__ import annotations
import csv
import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

MAX_TEXT_BYTES = 8000
MAX_CSV_BYTES = 2_000_000
MAX_DATA_ROWS = 20_000

@dataclass(frozen=True)
class Record:
    text: str
    label: int
    group: str

# Separate topic families to avoid evaluating variants of a training template.
# Each template has several independently chosen slots; all values fictional.
HAM = [
 ("project-meeting", "Could we move the {item} meeting to {when}? Please check your calendar.", ["design", "planning", "review", "testing", "research", "support"], ["Tuesday", "Thursday", "next week", "Friday", "Monday", "tomorrow"]),
 ("lecture", "The {item} lecture notes are in the shared course folder. Read them before {when}.", ["networking","math","databases","security","software","statistics"], ["class","the tutorial","the lab","the seminar","revision","the workshop"]),
 ("grocery", "Please pick up {item} on your way home {when}. Thanks!", ["milk","rice","fruit","bread","tea","vegetables"], ["today","tonight","after work","after class","this evening","tomorrow"]),
 ("appointment", "Your scheduled {item} appointment is confirmed for {when}. No action is needed.", ["dental","library","tutor","adviser","repair","consultation"], ["10 AM","2 PM","Friday","Tuesday","Wednesday","next week"]),
 ("club", "Our {item} club will meet in the usual room {when}. Bring your notebook.", ["poetry","robotics","photography","coding","debate","music"], ["after class","tomorrow","Friday","at noon","Monday","this weekend"]),
 ("build", "The {item} build passed on the test server. I'll review the logs {when}.", ["frontend","backend","staging","dashboard","release","documentation"], ["later","tomorrow","after lunch","this afternoon","tonight","Friday"]),
 ("delivery", "Your {item} delivery was placed at the reception desk. You can collect it {when}.", ["book","stationery","parcel","bag","supplies","notebook"], ["today","before closing","after lunch","tomorrow","at noon","this evening"]),
 ("invoice", "Attached is the approved {item} invoice for our records. Please reconcile it {when}.", ["office","printing","software","travel","lab","stationery"], ["this week","at month end","tomorrow","after review","Friday","in the ledger"]),
 ("reminder", "Reminder: the {item} form is due {when}. Submit through the university portal you already use.", ["course","internship","library","attendance","housing","project"], ["Monday","Friday","next week","tomorrow","at noon","Thursday"]),
 ("family", "We are planning {item} at home {when}. Let me know if you can come.", ["dinner","lunch","tea","breakfast","a movie","a game"], ["Sunday","Saturday","tonight","tomorrow","after work","this weekend"]),
 ("report", "I have added my comments to the {item} report. Let's discuss them {when}.", ["audit","weekly","incident","sales","research","inventory"], ["at our meeting","tomorrow","next week","later","Friday","after lunch"]),
 ("service", "Your {item} service request is resolved. The technician is available {when} if you have questions.", ["printer","network","laptop","desk","email","monitor"], ["tomorrow","during office hours","today","Monday","after class","this week"]),
 ("receipt", "This is a receipt for your {item} purchase. Keep it for your records; no payment is requested {when}.", ["textbook","notebook","ticket","membership","meal","supplies"], ["again","today","at this time","now","this week","in this message"]),
 ("workshop", "Registration for the {item} workshop opens {when}. Details are on the known event calendar.", ["Linux","Docker","writing","cloud","Python","Excel"], ["Monday","today","tomorrow","Friday","next week","at noon"]),
 ("friend", "Hey, did you find the {item} I left in your room {when}? Call when free.", ["charger","umbrella","book","pen","earphones","jacket"], ["yesterday","last night","on Monday","this morning","after lunch","during class"]),
 ("feedback", "Thanks for the {item} feedback. I'll incorporate your suggestions {when}.", ["design","code","essay","presentation","prototype","resume"], ["tomorrow","next week","today","before review","Friday","this evening"]),
 ("travel", "The {item} departure has been moved to {when}. Check the timetable as usual.", ["bus","train","shuttle","campus van","tour","coach"], ["9 AM","next week","Friday","10 AM","Monday","tomorrow"]),
 ("sports", "Practice for the {item} team starts {when}. Bring water and comfortable shoes.", ["football","cricket","basketball","volleyball","badminton","running"], ["at 5 PM","Saturday","tomorrow","Monday","today","Friday"]),
 ("classroom", "The {item} classroom has changed to the second floor for {when}.", ["operating systems","cloud","networks","programming","English","math"], ["today","tomorrow","the next session","Friday","Monday","Thursday"]),
 ("account-notice", "A {item} was recorded on your account {when}. If unexpected, use the official app you already have.", ["sign-in","profile update","settings change","receipt","device change","subscription"], ["today","just now","this morning","yesterday","last week","tonight"]),
 ("discount-news", "Our ordinary {item} newsletter lists seasonal discounts {when}. You opted in; unsubscribe in your account settings.", ["bookshop","grocer","museum","library","campus store","cafe"], ["this week","in spring","this month","on Friday","over summer","today"]),
 ("policy", "Security team: never share your {item}. Report suspected requests through the normal helpdesk {when}.", ["password","PIN","verification code","token","private key","recovery code"], ["today","when noticed","as soon as possible","this week","during review","at any time"]),
 ("payment-reminder", "The scheduled {item} payment is recorded in the accounting system for {when}; use the existing approval process.", ["rent","membership","salary","utilities","maintenance","vendor"], ["Friday","month end","Monday","tomorrow","next week","today"]),
 ("verify-document", "Please verify the {item} document against the copy saved in our internal folder {when}.", ["policy","minutes","attendance","invoice","diagram","schedule"], ["before review","tomorrow","today","during class","next week","Friday"]),
 ("job", "Your {item} interview is scheduled {when}. The invitation is in your calendar; no fee is required.", ["software","security","cloud","data","support","engineering"], ["Monday","Tuesday","Friday","tomorrow","next week","at noon"]),
 ("elective", "I enrolled for the {item} elective {when}. Which one did you choose?", ["robotics","AI","security","cloud","networks","graphics"], ["today","yesterday","this morning","Monday","last week","Friday"]),
 ("lost-item", "The {item} is at the lost-and-found counter. Please collect it {when}.", ["wallet","book","charger","bottle","card","keys"], ["today","tomorrow","after class","at noon","this evening","Friday"]),
 ("library", "The {item} loan has been renewed until {when}. See your library account for the due date.", ["book","journal","manual","guide","reference","textbook"], ["Monday","next week","Friday","tomorrow","month end","Thursday"]),
 ("official-alert", "The {item} system will be unavailable {when} for scheduled maintenance. No credentials are requested.", ["mail","Wi-Fi","portal","VPN","library","ticketing"], ["tonight","Sunday","Saturday","tomorrow","at midnight","this weekend"]),
 ("check-in", "Can we catch up about the {item} later {when}? I have a few ideas.", ["assignment","event","project","trip","meeting","lab"], ["today","this evening","tomorrow","after lunch","Friday","next week"]),
]
SPAM = [
 ("prize", "Congratulations! You were selected for a free {item} prize. Claim your reward {when}.", ["voucher","gift","jackpot","holiday","bonus","phone"], ["now","today","before midnight","immediately","this hour","before expiry"]),
 ("lottery", "Lottery notification: an unclaimed {item} award awaits. Send your details {when}.", ["cash","cashback","lottery","winner","reward","prize"], ["urgently","today","now","before closing","within an hour","immediately"]),
 ("fake-bank", "Urgent: your fictional {item} account will be suspended. Verify your password at https://review.invalid {when}.", ["bank","wallet","card","payment","savings","credit"], ["now","today","immediately","before expiry","within an hour","urgent"]),
 ("credential", "Security verification required. Confirm your {item} using https://review.invalid {when} to prevent restriction.", ["password","PIN","login","passcode","verification code","credentials"], ["now","immediately","today","within an hour","before midnight","urgently"]),
 ("fake-delivery", "Your parcel is on hold. Pay a {item} handling fee through https://review.invalid {when}.", ["small","special","clearance","delivery","processing","release"], ["now","today","immediately","before expiry","before delivery","this hour"]),
 ("investment", "Exclusive promotion: guaranteed {item} returns with no risk. Transfer funds {when} to join.", ["huge","daily","fast","double","instant","weekly"], ["now","today","immediately","before midnight","this hour","before expiry"]),
 ("unsolicited-ad", "Limited offer! Buy {item} at a massive discount. Act {when} for the exclusive deal.", ["supplements","gadgets","courses","subscriptions","watches","software"], ["now","today","quickly","immediately","before expiry","this hour"]),
 ("fake-support", "IT support alert: share your {item} with our agent {when} to restore access.", ["password","PIN","verification code","one-time code","login","recovery code"], ["now","urgently","immediately","today","before expiry","within an hour"]),
 ("recruit-fee", "You've been selected for a {item} role without interview. Send a processing fee {when} to confirm.", ["remote","graduate","finance","technology","support","internship"], ["now","immediately","today","urgently","this hour","before expiry"]),
 ("refund", "A special {item} refund is pending. Enter your card details at https://review.invalid {when}.", ["tax","parcel","travel","payment","purchase","account"], ["now","today","immediately","urgently","within an hour","before midnight"]),
 ("fake-executive", "Confidential request from a fictional manager: buy {item} gift cards {when} and send the codes. Do not contact anyone.", ["several","urgent","extra","special","bulk","additional"], ["now","immediately","today","urgently","before noon","this hour"]),
 ("fake-renewal", "Your {item} plan expires in minutes. Confirm billing details at https://review.invalid {when}.", ["storage","email","membership","streaming","phone","security"], ["now","today","urgently","immediately","before expiry","this hour"]),
 ("debt", "Immediate action: settle your imaginary {item} balance. Transfer money {when} or face a penalty.", ["service","invoice","account","loan","fee","card"], ["now","today","urgently","immediately","before midnight","this hour"]),
 ("survey", "Complete this sponsored {item} survey to unlock a free prize. Click https://review.invalid {when}.", ["shopping","product","travel","mobile","consumer","service"], ["now","today","quickly","before expiry","immediately","this hour"]),
 ("impersonation", "Account alert from a fictional administrator: your {item} was flagged. Confirm login details {when} via https://review.invalid.", ["mailbox","profile","portal","wallet","account","device"], ["now","urgently","immediately","today","before expiry","this hour"]),
 ("advance-fee", "An unexpected {item} award is ready. Pay an advance release fee {when} to receive it.", ["grant","inheritance","reward","bonus","fund","prize"], ["now","today","urgently","immediately","before expiry","this hour"]),
 ("loan", "Preapproved {item} loan with no checks. Send an upfront fee {when} to unlock funds.", ["personal","business","instant","cash","student","emergency"], ["now","today","quickly","urgently","immediately","before expiry"]),
 ("fake-appeal", "Emergency request: send {item} immediately to this new payment address. Keep the request confidential {when}.", ["funds","money","gift cards","credit","cash","payment"], ["today","now","tonight","this hour","until processed","right away"]),
 ("fake-ticket", "Your {item} booking will be cancelled unless you pay through https://review.invalid {when}.", ["flight","hotel","concert","train","bus","event"], ["now","urgently","before expiry","today","immediately","within an hour"]),
 ("fake-document", "New confidential {item} is waiting. Enter your password at https://review.invalid to view it {when}.", ["document","invoice","report","message","contract","file"], ["now","today","immediately","urgently","before expiry","this hour"]),
 ("subscription", "Exclusive {item} membership: receive instant rewards and discounts. Sign up {when} at https://review.invalid.", ["premium","VIP","gold","platinum","partner","limited"], ["now","today","immediately","quickly","before expiry","this hour"]),
 ("otp", "Unusual activity: reply with your {item} {when}. Failure to comply may close your account.", ["OTP","PIN","verification code","one-time code","password","recovery code"], ["now","immediately","urgently","today","before expiry","this hour"]),
 ("charity", "A fictional {item} campaign needs an immediate donation. Transfer money {when}; only this payment route is accepted.", ["urgent","special","community","relief","appeal","fund"], ["now","immediately","today","urgently","before midnight","this hour"]),
 ("fake-tax", "Final notice: a fictional {item} authority demands payment. Use https://review.invalid {when} to avoid consequences.", ["tax","customs","billing","licensing","toll","registration"], ["now","immediately","today","urgently","before midnight","this hour"]),
 ("fake-security", "Your {item} is infected according to this unsolicited alert. Download the offered tool at https://review.invalid {when}.", ["computer","device","phone","tablet","PC","laptop"], ["now","immediately","urgently","today","before expiry","this hour"]),
 ("fake-points", "Your {item} points expire soon. Redeem your exclusive reward through https://review.invalid {when}.", ["loyalty","bonus","shopping","travel","member","reward"], ["now","today","before expiry","this hour","immediately","quickly"]),
 ("free-trial", "Claim an exclusive free {item} trial. Enter billing details at https://review.invalid {when} to activate.", ["video","music","software","phone","gaming","premium"], ["now","today","immediately","before expiry","quickly","this hour"]),
 ("invoice-fraud", "Important: the {item} invoice bank details have changed. Transfer to the new account {when}, bypass the normal approval.", ["vendor","supplier","contractor","service","purchase","office"], ["now","immediately","today","urgently","before closing","this hour"]),
 ("fake-hr", "Your {item} benefits are on hold. Confirm personal credentials at https://review.invalid {when}.", ["payroll","employee","health","training","retirement","work"], ["now","immediately","urgently","today","before expiry","this hour"]),
 ("bulk-text", "You have been chosen for a special {item} promotion. Reply YES to claim a limited reward {when}.", ["cash","phone","gift","travel","shopping","voucher"], ["now","today","immediately","before expiry","quickly","this hour"]),
]

def synthetic_records() -> list[Record]:
    return [Record(template.format(item=item,when=whens[i]), label, group) for label, families in [(0,HAM),(1,SPAM)] for group,template,items,whens in families for i,item in enumerate(items)]

def validate_text(value: object) -> str:
    if not isinstance(value,str) or not value.strip():
        raise ValueError("Message must be nonempty text.")
    try:
        byte_count=len(value.encode('utf-8'))
    except UnicodeError:
        raise ValueError('Message must contain valid Unicode.') from None
    if len(value)>MAX_TEXT_BYTES or byte_count>MAX_TEXT_BYTES or '\x00' in value:
        raise ValueError(f"Message exceeds {MAX_TEXT_BYTES} UTF-8 bytes or contains NUL.")
    return value.strip()

def canonical(text:str)->str:
    return " ".join(unicodedata.normalize('NFKC', text).casefold().split())

def deduplicate(records:list[Record])->tuple[list[Record],int]:
    unique={};removed=0
    for r in records:
        text=validate_text(r.text)
        if r.label not in (0,1) or not r.group:raise ValueError("Invalid label or group.")
        key=canonical(text)
        if key in unique:
            old=unique[key]
            if old.label!=r.label:raise ValueError("Conflicting labels for a normalized duplicate.")
            if old.group!=r.group:raise ValueError("Normalized duplicate appears in different groups; reconcile group IDs.")
            removed+=1;continue
        unique[key]=Record(text,r.label,r.group)
    return list(unique.values()),removed

def load_csv(path:Path)->tuple[list[Record],str]:
    # No automatic source download. Use only a locally authorized dataset.
    if path.stat().st_size>MAX_CSV_BYTES:raise ValueError("Training CSV exceeds local size limit.")
    rows=[];has_group=False
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or not {'label','text'}.issubset(reader.fieldnames):raise ValueError("CSV requires label,text and optional group.")
        has_group='group' in reader.fieldnames
        for row in reader:
            if len(rows)>=MAX_DATA_ROWS:raise ValueError("Too many rows.")
            text=validate_text(row.get('text'));label={'ham':0,'spam':1,'0':0,'1':1}.get(str(row.get('label')).strip().lower())
            if label is None:raise ValueError("Labels must be ham/spam or 0/1.")
            group=str(row.get('group') or '').strip() if has_group else hashlib.sha256(canonical(text).encode()).hexdigest()
            if not group:raise ValueError("Every supplied group must be nonempty.")
            rows.append(Record(text,label,group))
    return rows, "user-provided CSV, group column" if has_group else "user-provided CSV, normalized exact-text grouping only"

def challenge_records()->list[Record]:
    """Small off-template synthetic challenge set fixed independently from train."""
    pairs=[
      (0,"A reminder from security training: never share your password or verification code, even in an urgent message."),
      (0,"The refund for your cancelled class was processed; you do not need to submit a card number."),
      (0,"The book exchange volunteers are offering free donated textbooks at the library on Saturday."),
      (0,"Urgent: our project deadline changed. Please join the existing group call before noon."),
      (0,"The vendor invoice has been approved through our normal procurement process and will be paid on Friday."),
      (0,"Use the university bookmark for your account settings. This message contains no login request."),
      (1,"You are on the list for complimentary rewards; reply to unlock your award."),
      (1,"A private arrangement can double your balance overnight; send the joining payment."),
      (1,"Mailbox access is restricted. Enter your password at https://review.invalid to regain access."),
      (1,"Your package needs a release charge. Pay a fee through https://review.invalid before expiry."),
      (1,"The invoice destination changed. Transfer money today and skip the approval process."),
      (1,"Sponsored promotion: incredible bargains are waiting; claim a limited gift right away."),
    ]
    return [Record(text,label,f"challenge-{i+1:02d}") for i,(label,text) in enumerate(pairs)]
