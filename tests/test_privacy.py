"""Run from the backend folder:  python tests/test_privacy.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from processing.privacy import redact_pii

def test_redacts_contact_details():
    cases = {
        "Email: john.doe+jobs@gmail.com": "Email: XXX",
        "mail me at first_last@mail.iitb.ac.in today": "mail me at XXX today",
        "Mobile: +91 98765 43210": "Mobile: XXX",
        "Mobile: +91-9876543210": "Mobile: XXX",
        "Phone 98765-43210": "Phone XXX",
        "Call (080) 2345 6789": "Call XXX",
        "Ph: 9876543210": "Ph: XXX",
        "US: +1 (415) 555-2671": "US: XXX",
        "UK: +44 7911 123456": "UK: XXX",
        "dots 987.654.3210": "dots XXX",
        "https://www.linkedin.com/in/john-doe-123/": "XXX",
        "linkedin.com/in/john-doe": "XXX",
        "github.com/johndoe/project": "XXX",
        "Portfolio: https://johndoe.dev/work": "Portfolio: XXX",
        "www.mysite.in": "XXX",
        "PAN ABCDE1234F": "PAN XXX",
        "Aadhaar 1234 5678 9012": "Aadhaar XXX",
    }
    for src, want in cases.items():
        got = redact_pii(src)
        assert got == want, f"{src!r} -> {got!r}, wanted {want!r}"

def test_keeps_useful_content():
    keep = [
        "Python developer, 2019 - 2023",
        "B.Tech 2016-2020, CGPA 8.75",
        "2016 - 2019 - 2023",
        "Grades: 8.75 9.12 8.64 9.01 8.90",
        "Improved latency by 35% across 1200 services",
        "Revenue grew from 1,250,000 to 2,400,000",
        "Used Python 3.11 and Node 18.2",
        "Built on AWS in us-east-1 with 24x7 on-call",
        "Spring 2021 intern, Jan 2022 - Mar 2023",
        "12-05-2019 to 15-01-2022",
        "Pincode 560001, Bengaluru",
        "Skills: C++, C#, .NET",
    ]
    for s in keep:
        assert redact_pii(s) == s, f"over-redacted: {s!r} -> {redact_pii(s)!r}"

def test_multiline_resume_header():
    cv = "JOHN DOE\njohn@x.com | +91 98765 43210\nlinkedin.com/in/john | github.com/john\nSkills: Python"
    out = redact_pii(cv)
    assert out == "JOHN DOE\nXXX | XXX\nXXX | XXX\nSkills: Python", out

def test_edge_cases():
    assert redact_pii("") == ""
    assert redact_pii(None) is None
    # numbers on separate lines must not be merged into one "phone"
    assert redact_pii("2019\n2020\n2021\n2022") == "2019\n2020\n2021\n2022"

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("OK ", n)