import sqlite3

conn = sqlite3.connect("repomind.db")
cur = conn.cursor()

print("--- REPOSITORIES ---")
cur.execute("SELECT id, github_repo_id, full_name, name, owner, html_url FROM repositories")
repos = cur.fetchall()
for r in repos:
    print(r)

print("\n--- CODE INDEX STATUS ---")
cur.execute("SELECT repository_id, status, total_files, indexed_chunks, commit_sha, last_indexed_at FROM code_index_statuses")
statuses = cur.fetchall()
for s in statuses:
    print(s)

print("\n--- ISSUES COUNT PER REPO ---")
cur.execute("SELECT repository_id, count(*) FROM issues GROUP BY repository_id")
print(cur.fetchall())

print("\n--- SAMPLE ISSUES ---")
cur.execute("SELECT id, repository_id, issue_number, title, state, labels FROM issues LIMIT 20")
issues = cur.fetchall()
for iss in issues:
    print(iss)

print("\n--- ISSUE ANALYSES ---")
cur.execute("SELECT id, issue_id, category, priority, confidence, root_cause_hypothesis, fix_target_file FROM issue_analyses LIMIT 10")
analyses = cur.fetchall()
for a in analyses:
    print(a)

conn.close()
