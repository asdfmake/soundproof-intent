from enum import Enum

class CallCenterIntent(str, Enum):
    GREETING = "user_greeting"
    ASKING_CREDIT = "user_asking_credit"
    BILLING_DISPUTE = "user_billing_dispute"
    TECH_SUPPORT = "user_tech_support"
    NOT_SPECIFIED = "not_specified"
