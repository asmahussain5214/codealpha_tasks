
FEATURE_COLUMNS = [
    f"Attribute{i}" for i in range(1, 21)
]

NUMERIC_FIELDS = {
    "Attribute2": {
        "label": "Credit Duration",
        "min": 4,
        "max": 72,
        "default": 12,
        "unit": "months",
    },
    "Attribute5": {
        "label": "Credit Amount",
        "min": 250,
        "max": 18424,
        "default": 2500,
        "unit": "DM (dataset currency)",
    },
    "Attribute8": {
        "label": "Installment Rate",
        "min": 1,
        "max": 4,
        "default": 2,
        "unit": "percentage category (1–4)",
    },
    "Attribute11": {
        "label": "Years at Current Residence",
        "min": 1,
        "max": 4,
        "default": 2,
        "unit": "years category (1–4)",
    },
    "Attribute13": {
        "label": "Age",
        "min": 19,
        "max": 75,
        "default": 30,
        "unit": "years",
    },
    "Attribute16": {
        "label": "Existing Credits at This Bank",
        "min": 1,
        "max": 4,
        "default": 1,
        "unit": "credits",
    },
    "Attribute18": {
        "label": "People Supported",
        "min": 1,
        "max": 2,
        "default": 1,
        "unit": "people",
    },
}

CATEGORICAL_OPTIONS = {
    "Attribute1": {
        "label": "Checking Account Status",
        "options": {
            "A11": "Below 0 DM",
            "A12": "0–200 DM",
            "A13": "200 DM or above",
            "A14": "No checking account",
        },
    },
    "Attribute3": {
        "label": "Credit History",
        "options": {
            "A30": "No credits / all paid back duly",
            "A31": "All credits at this bank paid back duly",
            "A32": "Existing credits paid back duly so far",
            "A33": "Delay in paying off credits",
            "A34": "Critical account / other credits elsewhere",
        },
    },
    "Attribute4": {
        "label": "Purpose of Credit",
        "options": {
            "A40": "New car",
            "A41": "Used car",
            "A42": "Furniture / equipment",
            "A43": "Radio / television",
            "A44": "Domestic appliances",
            "A45": "Repairs",
            "A46": "Education",
            "A47": "Vacation",
            "A48": "Retraining",
            "A49": "Business / other",
        },
    },
    "Attribute6": {
        "label": "Savings Account / Bonds",
        "options": {
            "A61": "Below 100 DM",
            "A62": "100–500 DM",
            "A63": "500–1000 DM",
            "A64": "1000 DM or above",
            "A65": "Unknown / no savings account",
        },
    },
    "Attribute7": {
        "label": "Present Employment",
        "options": {
            "A71": "Unemployed",
            "A72": "Less than 1 year",
            "A73": "1–4 years",
            "A74": "4–7 years",
            "A75": "7 years or more",
        },
    },
    "Attribute9": {
        "label": "Personal Status and Sex",
        "options": {
            "A91": "Male — divorced / separated",
            "A92": "Female — divorced / separated / married",
            "A93": "Male — single",
            "A94": "Male — married / widowed",
        },
    },
    "Attribute10": {
        "label": "Other Debtors / Guarantors",
        "options": {
            "A101": "None",
            "A102": "Co-applicant",
            "A103": "Guarantor",
        },
    },
    "Attribute12": {
        "label": "Property",
        "options": {
            "A121": "Real estate",
            "A122": "Building society savings / life insurance",
            "A123": "Car or other property",
            "A124": "Unknown / no property",
        },
    },
    "Attribute14": {
        "label": "Other Installment Plans",
        "options": {
            "A141": "Bank",
            "A142": "Stores",
            "A143": "None",
        },
    },
    "Attribute15": {
        "label": "Housing",
        "options": {
            "A151": "Rent",
            "A152": "Own",
            "A153": "Free",
        },
    },
    "Attribute17": {
        "label": "Job",
        "options": {
            "A171": "Unemployed / unskilled non-resident",
            "A172": "Unskilled resident",
            "A173": "Skilled employee / official",
            "A174": "Management / self-employed / highly qualified",
        },
    },
    "Attribute19": {
        "label": "Telephone",
        "options": {
            "A191": "No telephone",
            "A192": "Telephone registered under customer's name",
        },
    },
    "Attribute20": {
        "label": "Foreign Worker",
        "options": {
            "A201": "Yes",
            "A202": "No",
        },
    },
}
