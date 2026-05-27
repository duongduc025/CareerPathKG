"""Sample data for CV assessment against one CareerPathKG job node."""

SAMPLE_CV_SKILLS = [
    "Sử dụng Python cho phân tích dữ liệu (pandas, numpy)",
    "Thành thạo SQL để truy vấn database",
    "Trực quan hóa dữ liệu bằng Power BI và Tableau",
    "Sử dụng Excel và Google Sheets thành thạo",
    "Có kinh nghiệm phân tích và làm báo cáo",
    "Hiểu biết về ngành game mobile",
    "Kỹ năng giao tiếp tốt",
    "Tiếng Anh đọc hiểu",
]


SAMPLE_CATEGORY_WEIGHTS = {
    "Professional Skills": 0.4,
    "Tools & Technologies": 0.3,
    "Soft Skills": 0.1,
    "Domain Experience": 0.2,
}


SAMPLE_JOB_NODE = {
    "node_id": "Data Analyst||Junior",
    "title": "Data Analyst",
    "level": "Junior",
    "requirements": [
        {
            "name": "Kiến thức về kinh tế, tài chính, quản trị kinh doanh",
            "category": "Professional Skills",
            "weight": 0.0152,
        },
        {
            "name": "Tư duy hướng dữ liệu, chủ động và trách nhiệm cao",
            "category": "Professional Skills",
            "weight": 0.0909,
        },
        {
            "name": "Kiến thức về ngành ứng dụng và game mobile",
            "category": "Domain Experience",
            "weight": 0.8939,
        },
        {
            "name": "Thành thạo Excel hoặc Google Sheets",
            "category": "Tools & Technologies",
            "weight": 0.1126,
        },
        {
            "name": "Sử dụng SQL để truy vấn dữ liệu",
            "category": "Tools & Technologies",
            "weight": 0.1937,
        },
        {
            "name": "Sử dụng Python cho phân tích dữ liệu",
            "category": "Tools & Technologies",
            "weight": 0.3518,
        },
        {
            "name": "Thành thạo các công cụ BI (Tableau, Power BI,...)",
            "category": "Tools & Technologies",
            "weight": 0.1561,
        },
        {
            "name": "Kỹ năng phân tích và tư duy phản biện",
            "category": "Soft Skills",
            "weight": 0.4954,
        },
        {
            "name": "Khả năng trình bày dữ liệu dễ hiểu",
            "category": "Soft Skills",
            "weight": 0.1446,
        },
        {
            "name": "Kỹ năng giao tiếp tốt",
            "category": "Soft Skills",
            "weight": 0.2985,
        },
        {
            "name": "Kinh nghiệm phân tích và báo cáo dữ liệu",
            "category": "Professional Skills",
            "weight": 0.9586,
        },
        {
            "name": "Thành thạo tiếng Anh",
            "category": "Domain Experience",
            "weight": 0.0414,
        },
    ],
}
