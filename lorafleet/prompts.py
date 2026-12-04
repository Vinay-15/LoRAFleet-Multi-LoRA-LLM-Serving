"""Fixed prompt pool for traces. Prompt content does not change serving cost much;
prompt length does, so the pool mixes short and long prompts from the three tasks."""

SQL = [
    "Table: employees(id, name, dept, salary). Question: Which department has the highest average salary? Write the SQL query.",
    "Table: orders(id, customer_id, total, created_at). Question: List the 5 customers with the largest total spend in 2025. Write the SQL query.",
    "Tables: students(id, name), enrollments(student_id, course_id, grade), courses(id, title). Question: For each course title, how many students received grade A? Write the SQL query.",
    "Table: flights(id, origin, destination, departure, arrival, airline). Question: Which airline has the most flights leaving Denver after 6 pm? Write the SQL query.",
    "Table: products(id, name, category, price, stock). Question: Which categories have more than 10 products that are out of stock? Write the SQL query.",
]

SUMMARY = [
    "Summarize this dialogue.\nAmy: Are we still on for lunch tomorrow?\nBen: Yes, 12:30 at the Thai place.\nAmy: Great, I'll book a table.",
    "Summarize this dialogue.\n#Person1#: I'd like to return this jacket, it's too small.\n#Person2#: Do you have the receipt?\n#Person1#: Yes, here it is. Could I exchange it for a larger size instead?\n#Person2#: Of course, we have it in large. Let me get one from the back.",
    "Summarize this dialogue.\nManager: The release slipped because the integration tests kept failing on the staging cluster.\nEngineer: We traced it to a stale config map. It's fixed now and the pipeline is green.\nManager: Then let's ship Thursday and add a check for stale configs to the runbook.\nEngineer: Agreed, I'll write it up today.",
    "Summarize this dialogue.\nDoctor's office: We need to reschedule your appointment on Monday.\nPatient: Is Wednesday morning possible?\nDoctor's office: We have 9:15 or 10:40 available.\nPatient: 9:15 works, thank you.",
]

MATH = [
    "A train travels 180 km in 2.5 hours. At the same speed, how far does it travel in 4 hours? Explain step by step.",
    "Sara buys 3 notebooks at $4 each and 2 pens at $1.50 each. She pays with a $20 bill. How much change does she get? Show your work.",
    "A rectangle has a perimeter of 54 cm and its length is twice its width. What is its area? Solve step by step.",
    "A store discounts a $80 item by 25%, then adds 8% sales tax to the discounted price. What is the final price? Explain.",
    "There are 120 students. 45% play soccer, 30% play basketball and 10% play both. How many play neither? Solve step by step.",
]

SUPPORT = [
    "How can I cancel an order that I placed yesterday?",
    "I was charged twice for the same purchase. What should I do to get a refund?",
    "My package shows as delivered but I never received it. Can you help me track it down?",
    "How do I change the shipping address on an order that has not shipped yet?",
]

GENERAL_PREFIX = (
    "You are a helpful assistant for an internal analytics team. Answer precisely and keep the reasoning short. "
)

POOL = [p for p in SQL + SUMMARY + MATH + SUPPORT] + [GENERAL_PREFIX * 4 + p for p in SQL + SUMMARY + MATH + SUPPORT]
