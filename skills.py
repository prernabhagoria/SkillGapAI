# skills.py

# A dictionary to store categorized skills.
# Keys are the four main categories required for Milestone 2.
SKILL_CATEGORIES = {
    'technical_skills': [
        # -- Programming Languages --
        'Python', 'Java', 'C++', 'C', 'C#', 'JavaScript', 'TypeScript',
        'Go', 'Golang', 'Rust', 'Kotlin', 'Swift', 'PHP', 'Ruby', 'Perl', 'Scala',
        'R', 'MATLAB', 'Lua', 'Dart', 'Assembly', 'Fortran',
        
        # -- Theoretical Concepts (CS Fundamentals) --
        'Data Structures', 'Algorithms', 'DSA', 'Object-Oriented Programming',
        'OOP', 'OOPS', 'Operating Systems', 'OS', 'Computer Networks',
        'Database Management Systems', 'DBMS', 'Distributed Systems',
        'System Design', 'Compiler Design', 'Concurrency', 'Parallel Computing',
        
        # -- Operating Systems --
        'Linux', 'Ubuntu', 'CentOS', 'Windows', 'MacOS', 'Bash', 'PowerShell',
        'Unix', 

        # -- Cybersecurity --
        'Cybersecurity', 'Network Security', 'Penetration Testing', 'Ethical Hacking',
        'Cryptography', 'Vulnerability Assessment', 'Incident Response', 'SIEM',
        'Digital Forensics', 'Malware Analysis',

         # -- Machine Learning / AI / Data Science --
        'Machine Learning', 'Deep Learning', 'NLP', 'Natural Language Processing',
        'Computer Vision', 'Data Analysis', 'Data Science',

        # -- Web Development (Frontend) --
        'HTML', 'CSS'
    ],

    'tools_frameworks': [
        # -- Web Development (Frontend) --
        'React', 'React.js', 'Angular', 'Vue', 'Vue.js',
        'jQuery', 'Bootstrap', 'Tailwind CSS', 'Sass', 'Less', 'Webpack',
        'Vite', 'Svelte', 'Gatsby', 'Next.js', 'Nuxt.js',
        
        # -- Web Development (Backend) --
        'Node.js', 'Express', 'Express.js', 'Django', 'Flask', 'FastAPI',
        'Ruby on Rails', 'ASP.NET', 'Laravel', 'Spring Boot', 'Spring Framework',
        'Koa.js', 'NestJS', 'Phoenix',
        
        # -- Databases --
        'SQL', 'MySQL', 'PostgreSQL', 'SQLite', 'MongoDB', 'Redis',
        'Oracle', 'Microsoft SQL Server', 'NoSQL', 'Firebase', 'Cassandra',
        'DynamoDB', 'Elasticsearch', 'MariaDB', 'Neo4j',
        
        # -- Cloud & DevOps --
        'AWS', 'Amazon Web Services', 'Azure', 'Microsoft Azure',
        'GCP', 'Google Cloud Platform', 'Docker', 'Kubernetes', 'Jenkins',
        'Git', 'GitHub', 'GitLab', 'CI/CD', 'Terraform', 'Ansible',
        'Puppet', 'Chef', 'Vagrant', 'Serverless', 'OpenShift', 'Nagios', 'Prometheus',
        'Grafana', 'Jira', 'Confluence',
        
        # -- Machine Learning / AI / Data Science --
        'TensorFlow','PyTorch', 'Keras', 'Scikit-learn', 'Pandas', 'NumPy', 
        'Matplotlib','Seaborn', 'SciPy', 'OpenCV', 'Hugging Face', 'Spark', 
        'Hadoop','Tableau', 'Power BI', 'ETL',
        
        # -- Cybersecurity --
        'Wireshark', 'Metasploit', 'Nmap',
        'Burp Suite', 'Kali Linux', 'OWASP', 'Firewall', 'VPN',
        'IDS/IPS', 'Authentication', 'Authorization',
        
        # -- Software Engineering & Tools --
        'Agile', 'Scrum', 'RESTful API', 'REST',
        'GraphQL', 'SOAP', 'Microservices', 'Software Development Life Cycle',
        'SDLC', 'LaTeX', 'TDD', 'BDD', 'UML', 'Design Patterns', 'Version Control', 'Maven', 'Gradle'
    ],

    'certifications': [
        # -- Certifications (extracted and expanded) --
        'ISO 27001', 'NIST', 'CompTIA Security+', 'CEH', 'Certified Ethical Hacker',
        'CISSP', 'CISM', 'AWS Certified Solutions Architect', 'AWS Certified Cloud Practitioner',
        'Microsoft Azure Fundamentals', 'AZ-900', 'Google Certified Professional Cloud Architect',
        'PMP', 'Project Management Professional', 'Certified ScrumMaster', 'CSM'
    ],

    'soft_skills': [
        # -- Soft Skills --
        'Communication', 'Teamwork', 'Problem Solving', 'Leadership',
        'Time Management', 'Adaptability', 'Critical Thinking', 'Creativity',
        'Collaboration', 'Work Ethic', 'Interpersonal Skills', 'Attention to Detail',
        'Mentoring', 'Public Speaking', 'Conflict Resolution', 'Negotiation',
        'Presentation Skills', 'Emotional Intelligence'
    ]
}

# A dictionary for mapping common abbreviations to their full skill names.
ABBREVIATIONS = {
    'ML': 'Machine Learning', 'DL': 'Deep Learning', 'NLP': 'Natural Language Processing',
    'AI': 'Artificial Intelligence', 'CV': 'Computer Vision', 'NN': 'Neural Networks',
    'CNN': 'Convolutional Neural Networks', 'RNN': 'Recurrent Neural Networks',
    'JS': 'JavaScript', 'TS': 'TypeScript', 'SQL': 'SQL', # Mapped SQL to itself
    'OOP': 'Object-Oriented Programming', 'OOPS': 'Object-Oriented Programming',
    'K8s': 'Kubernetes', 'CI/CD': 'CI/CD', # Mapped to itself
    'API': 'RESTful API', 'REST': 'RESTful API', # Mapped to specific API type
    'AWS': 'AWS', 'GCP': 'Google Cloud Platform', # Mapped to themselves/full
    'OS': 'Operating Systems', 'DBMS': 'Database Management Systems',
    'SDLC': 'Software Development Life Cycle', 'DSA': 'Data Structures', # Mapped to Data Structures
    'TDD': 'Test-Driven Development', 'BDD': 'Behavior-Driven Development',
    'IDE': 'Integrated Development Environment',
    'BI': 'Business Intelligence', 'ETL': 'ETL', # Mapped to itself
    'QA': 'Quality Assurance',
    'UX': 'User Experience', 'UI': 'User Interface', 'SEO': 'Search Engine Optimization',
    'CRM': 'Customer Relationship Management', 'ERP': 'Enterprise Resource Planning',
    'SaaS': 'Software as a Service', 'PaaS': 'Platform as a Service',
    'IaaS': 'Infrastructure as a Service', 'VM': 'Virtual Machine',
    'VPN': 'VPN', 'IDS/IPS': 'IDS/IPS', # Mapped to themselves
    'SIEM': 'SIEM', 'GDPR': 'General Data Protection Regulation',
    'HIPAA': 'Health Insurance Portability and Accountability Act',
    'ISO': 'ISO 27001', 'NIST': 'NIST', # Mapped to themselves
    'PM': 'Project Management', 'UI/UX': 'User Interface/User Experience',
    'PO': 'Product Owner', 'SM': 'Scrum Master', 'SME': 'Subject Matter Expert',
    'PMP': 'Project Management Professional', 'CEH': 'Certified Ethical Hacker',
    'CSM': 'Certified ScrumMaster'
}

def get_category_for_skill(skill_text: str) -> str:
    """Finds the category for a given skill (case-insensitive)."""
    
    # First, normalize the skill text (e.g., 'ML' -> 'Machine Learning')
    normalized_skill = ABBREVIATIONS.get(skill_text.upper(), skill_text)
    
    # Check the normalized skill (case-insensitive) against all category lists
    for category, skills in SKILL_CATEGORIES.items():
        if normalized_skill.lower() in {s.lower() for s in skills}:
            return category
            
    # If the normalized skill wasn't found, check the *original* skill text
    # (This handles cases where an abbreviation itself, like 'AWS', is listed as the skill)
    if skill_text.lower() in {s.lower() for cat_skills in SKILL_CATEGORIES.values() for s in cat_skills}:
         for category, skills in SKILL_CATEGORIES.items():
            if skill_text.lower() in {s.lower() for s in skills}:
                return category
                
    return 'other' # Default category if not found