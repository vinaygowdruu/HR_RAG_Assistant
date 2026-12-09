"""Content of the fictional sample HR policies used for demos, tests and the golden dataset.

Arkavathi Technologies Pvt. Ltd. is an invented company. These texts are illustrative samples,
not legal advice and not any real organisation's policy.
"""

from __future__ import annotations

COMPANY = "Arkavathi Technologies Pvt. Ltd."

POLICIES: list[dict] = [
    {
        "id": "leave-policy",
        "title": "Leave Policy",
        "category": "leave",
        "effective_from": "2026-04-01",
        "sections": [
            (
                "1. Purpose and Scope",
                [
                    "This policy explains the types of leave available to employees of Arkavathi Technologies, how leave is earned, and how to apply for it.",
                    "It applies to all full-time employees on the company payroll in India. Interns and contractors are covered by their own engagement terms.",
                ],
            ),
            (
                "2. Leave Year",
                [
                    "The leave year runs from 1 January to 31 December. Leave balances are credited and reconciled on this calendar basis.",
                ],
            ),
            ("3. Annual Leave", []),
            (
                "3.1 Entitlement",
                [
                    "Every full-time employee earns 18 days of annual leave per leave year, credited at 1.5 days at the start of each month.",
                    "Employees who join mid-year earn annual leave on a pro-rata basis from their date of joining.",
                    "Annual leave can be used after completing 90 days of service, which is the probation period.",
                ],
            ),
            (
                "3.2 Carry Forward and Encashment",
                [
                    "Up to 10 days of unused annual leave can be carried forward to the next leave year. Any balance above 10 days lapses on 31 December.",
                    "Accumulated annual leave can be carried forward up to a maximum balance of 45 days at any time.",
                    "Unused annual leave is not encashed during employment. At separation, up to 30 days of annual leave balance is encashed at the basic salary rate.",
                ],
            ),
            (
                "3.3 Applying for Annual Leave",
                [
                    "Annual leave must be applied for in the HR portal at least 7 days in advance for leave of 3 days or more, and at least 1 day in advance for shorter leave.",
                    "The reporting manager approves or rejects the request within 3 working days.",
                ],
            ),
            (
                "4. Sick Leave",
                [
                    "Employees receive 10 days of sick leave per leave year. Sick leave cannot be carried forward and is not encashed.",
                    "A medical certificate from a registered medical practitioner is required for sick leave of more than 2 consecutive days.",
                ],
            ),
            (
                "5. Casual Leave",
                [
                    "Employees receive 6 days of casual leave per leave year for personal matters. Casual leave cannot exceed 3 consecutive days and lapses at the end of the year.",
                ],
            ),
            (
                "6. Maternity and Paternity Leave",
                [
                    "Women employees are entitled to 26 weeks of paid maternity leave for the first two children, of which up to 8 weeks may be taken before the expected delivery date.",
                    "For the third and subsequent child, maternity leave is 12 weeks.",
                    "Paternity leave is 10 working days, to be taken within 3 months of the birth or adoption of a child.",
                    "Adoption leave of 12 weeks is available to a woman employee who adopts a child below the age of 3 months.",
                ],
            ),
            (
                "7. Summary of Leave Types",
                [
                    (
                        "table",
                        [
                            ["Leave type", "Days per year", "Carry forward", "Encashable"],
                            ["Annual leave", "18", "Up to 10 days", "At separation, up to 30 days"],
                            ["Sick leave", "10", "No", "No"],
                            ["Casual leave", "6", "No", "No"],
                            ["Paternity leave", "10 working days per event", "No", "No"],
                        ],
                    ),
                ],
            ),
            (
                "8. Public Holidays",
                [
                    "The company observes 12 public holidays each year. The holiday list is published in the HR portal every December for the following year.",
                ],
            ),
        ],
    },
    {
        "id": "gratuity-policy",
        "title": "Gratuity Policy",
        "category": "gratuity",
        "effective_from": "2026-01-01",
        "sections": [
            (
                "1. Purpose",
                [
                    "This policy describes eligibility for gratuity and how it is calculated and paid, in line with the Payment of Gratuity Act, 1972.",
                ],
            ),
            (
                "2. Eligibility",
                [
                    "An employee becomes eligible for gratuity after completing 5 years of continuous service with the company.",
                    "The 5-year condition does not apply when employment ends due to the death or disablement of the employee.",
                    "Service of 4 years and 240 days or more in the fifth year is treated as 5 completed years for eligibility.",
                ],
            ),
            (
                "3. Calculation",
                [
                    "Gratuity is calculated as 15 days of last drawn salary for every completed year of service.",
                    "The formula is: Gratuity = (Last drawn salary x 15 x Years of service) / 26. Last drawn salary means basic salary plus dearness allowance.",
                    "A part year of more than 6 months is rounded up to a full year of service.",
                    (
                        "table",
                        [
                            ["Example", "Value"],
                            ["Last drawn basic + DA", "Rs 60,000 per month"],
                            ["Completed years of service", "7 years 8 months (rounded to 8)"],
                            ["Gratuity", "60,000 x 15 x 8 / 26 = Rs 2,76,923"],
                        ],
                    ),
                ],
            ),
            (
                "4. Maximum Amount",
                [
                    "The maximum gratuity payable is Rs 20,00,000 or the statutory ceiling in force at the time of separation, whichever is higher.",
                ],
            ),
            (
                "5. Payment",
                [
                    "Gratuity is paid within 30 days of the last working day, together with the final settlement.",
                    "Employees must nominate beneficiaries for gratuity in Form F within 30 days of completing one year of service. Nominations can be updated at any time in the HR portal.",
                ],
            ),
            (
                "6. Forfeiture",
                [
                    "Gratuity may be wholly or partly forfeited if employment is terminated for an act of wilful damage to company property, or for riotous or violent conduct, to the extent permitted by law.",
                ],
            ),
        ],
    },
    {
        "id": "insurance-policy",
        "title": "Employee Insurance Policy",
        "category": "insurance",
        "effective_from": "2026-04-01",
        "sections": [
            (
                "1. Overview",
                [
                    "The company provides group health, term life and personal accident insurance to all full-time employees from the date of joining.",
                ],
            ),
            ("2. Group Health Insurance (Mediclaim)", []),
            (
                "2.1 Sum Insured and Family Cover",
                [
                    "The group health policy has a sum insured of Rs 5,00,000 per family per policy year on a floater basis.",
                    "Covered family members are the employee, spouse and up to two dependent children below 25 years of age.",
                    "Employees may add dependent parents or parents-in-law (one set only) by paying an annual premium of Rs 12,000 per parent through payroll deduction.",
                ],
            ),
            (
                "2.2 Hospitalisation Benefits",
                [
                    "Pre-existing diseases are covered from day one. Maternity expenses are covered up to Rs 75,000 for a normal delivery and Rs 1,00,000 for a caesarean delivery.",
                    "Room rent is capped at 2% of the sum insured per day for a normal room and 4% per day for an ICU.",
                    "Cashless treatment is available at network hospitals. For non-network hospitals, reimbursement claims must be submitted within 30 days of discharge.",
                ],
            ),
            (
                "2.3 Adding a New Family Member",
                [
                    "A spouse or newborn child can be added within 30 days of marriage or birth by raising a request in the HR portal with supporting documents.",
                ],
            ),
            (
                "3. Term Life Insurance",
                [
                    "Term life cover is three times the annual cost to company (CTC), subject to a maximum of Rs 1,00,00,000.",
                ],
            ),
            (
                "4. Personal Accident Insurance",
                [
                    "Personal accident cover is Rs 25,00,000 for accidental death or permanent total disability, and a percentage of this amount for partial disability as per the policy schedule.",
                ],
            ),
            (
                "5. Cover After Leaving",
                [
                    "Insurance cover ends on the last working day. Employees may convert the health policy to an individual policy with the insurer within 15 days of leaving.",
                ],
            ),
        ],
    },
    {
        "id": "travel-policy",
        "title": "Domestic Travel and Expense Policy",
        "category": "travel",
        "effective_from": "2026-04-01",
        "sections": [
            (
                "1. Scope",
                [
                    "This policy covers business travel within India approved by the reporting manager. Travel must be booked through the company travel desk.",
                ],
            ),
            (
                "2. Mode of Travel",
                [
                    "Employees in grades L1 to L3 travel by economy class air or AC 2-tier rail. Grades L4 and above may travel by economy class air or AC 1st class rail.",
                    "Flights must be booked at least 14 days in advance where possible. Bookings made later need written justification in the travel request.",
                ],
            ),
            (
                "3. Hotel and Per Diem Limits",
                [
                    (
                        "table",
                        [
                            [
                                "Grade",
                                "Hotel per night (Tier 1 city)",
                                "Hotel per night (other cities)",
                                "Per diem per day",
                            ],
                            ["L1 - L3", "Rs 4,500", "Rs 3,000", "Rs 1,200"],
                            ["L4 - L5", "Rs 7,000", "Rs 5,000", "Rs 1,800"],
                            ["L6 and above", "Actuals", "Actuals", "Rs 2,500"],
                        ],
                    ),
                    "Tier 1 cities are Bengaluru, Mumbai, Delhi NCR, Chennai, Hyderabad, Kolkata and Pune.",
                    "The per diem covers meals, local conveyance and incidental expenses and does not need receipts.",
                ],
            ),
            (
                "4. Local Travel",
                [
                    "Use of a personal car for business is reimbursed at Rs 12 per km and a two-wheeler at Rs 5 per km.",
                ],
            ),
            (
                "5. Claims and Approval",
                [
                    "Expense claims must be submitted in the expense portal within 15 days of returning from the trip, with original receipts for all expenses above Rs 500.",
                    "Claims are reimbursed with the next monthly payroll after manager and finance approval.",
                    "Alcohol, personal entertainment, fines and penalties are not reimbursable.",
                ],
            ),
        ],
    },
    {
        "id": "wfh-policy",
        "title": "Work From Home Policy",
        "category": "wfh",
        "effective_from": "2026-07-01",
        "sections": [
            (
                "1. Hybrid Working Model",
                [
                    "The company follows a hybrid model. Employees work from the office at least 3 days a week, with Tuesday and Wednesday as core office days for all teams.",
                    "Employees may work from home for up to 2 days a week with their manager's agreement.",
                ],
            ),
            (
                "2. Eligibility",
                [
                    "Work from home is available after completing the 90-day probation period. Roles that require on-site presence, such as facilities and lab operations, are not eligible.",
                ],
            ),
            (
                "3. Extended Work From Home",
                [
                    "Full-time work from home for up to 4 weeks may be approved by the department head for medical reasons, caregiving or relocation. Longer periods need HR approval.",
                    "Work from a location outside India is not allowed without prior written approval from HR and Legal.",
                ],
            ),
            (
                "4. Equipment and Allowance",
                [
                    "The company provides a laptop and, on request, one external monitor for home use.",
                    "Employees on the hybrid model receive an internet allowance of Rs 1,000 per month, paid with salary.",
                ],
            ),
            (
                "5. Working Hours and Availability",
                [
                    "Employees working from home must be available during core hours of 10:30 AM to 4:30 PM IST and respond on official channels within 30 minutes during these hours.",
                ],
            ),
            (
                "6. Data Security",
                [
                    "Company data must be accessed only through the company VPN on company-issued devices. Printing confidential documents at home is not permitted.",
                ],
            ),
        ],
    },
    {
        "id": "final-settlement-policy",
        "title": "Separation and Full and Final Settlement Policy",
        "category": "settlement",
        "effective_from": "2026-01-01",
        "sections": [
            (
                "1. Resignation and Notice Period",
                [
                    "Employees resign by submitting a resignation request in the HR portal. The notice period is 30 days during probation and 60 days after confirmation.",
                    "The notice period may be shortened at the company's discretion, or bought out by the employee by paying basic salary for the unserved notice days.",
                    "Unused annual leave cannot be adjusted against the notice period.",
                ],
            ),
            (
                "2. Exit Clearance",
                [
                    "Before the last working day, the employee must return the laptop, ID card and any other company assets, and obtain clearance from IT, Finance, Admin and the reporting manager in the exit checklist.",
                ],
            ),
            (
                "3. Full and Final Settlement",
                [
                    "The full and final settlement is processed within 45 days of the last working day, once exit clearance is complete.",
                    "The settlement includes salary for days worked in the final month, encashment of eligible annual leave, gratuity if eligible, and pending approved reimbursements.",
                    "Deductions include notice period shortfall, unrecovered advances or loans, and the value of unreturned company assets.",
                ],
            ),
            (
                "4. Documents Issued",
                [
                    "The relieving letter and experience letter are issued on the last working day if exit clearance is complete, otherwise within 7 days of clearance.",
                    "Form 16 for the financial year is issued by 15 June of the following year.",
                    "The provident fund transfer or withdrawal is initiated by the employee on the EPFO portal using their UAN; HR approves the request within 7 working days.",
                ],
            ),
            (
                "5. Documents Required from the Employee",
                [
                    "The employee must submit the signed exit checklist, a no-dues declaration, and bank account details for the settlement payment if they have changed.",
                ],
            ),
        ],
    },
]
