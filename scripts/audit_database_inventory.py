import sqlite3

conn = sqlite3.connect("repomind.db")
cur = conn.cursor()

print("=" * 60)
print("REPOSITORIES IN REPOMIND.DB")
print("=" * 60)
cur.execute("SELECT id, name, full_name, language, stargazers_count, open_issues_count FROM repositories")
for row in cur.fetchall():
    print(f"ID {row[0]}: {row[2]} (Lang: {row[3]}, Stars: {row[4]}, Open Issues: {row[5]})")

print("\n" + "=" * 60)
print("CODE CHUNK SUMMARY PER REPOSITORY")
print("=" * 60)
cur.execute("""
    SELECT repository_id, 
           COUNT(*) as total_chunks, 
           COUNT(DISTINCT file_path) as distinct_files,
           MIN(start_line), MAX(end_line)
    FROM code_chunks 
    GROUP BY repository_id
""")
for row in cur.fetchall():
    print(f"Repo ID {row[0]}: {row[1]} chunks across {row[2]} distinct files (lines {row[3]} to {row[4]})")

print("\n" + "=" * 60)
print("PYTHON CODE CHUNKS IN REPOSITORY 7 (FASTAPI)")
print("=" * 60)
cur.execute("""
    SELECT file_path, COUNT(*) as cnt, MIN(start_line), MAX(end_line)
    FROM code_chunks
    WHERE repository_id = 7 AND file_path LIKE '%.py'
    GROUP BY file_path
    LIMIT 15
""")
py_chunks = cur.fetchall()
print(f"Found {len(py_chunks)} sample python files in Repo 7:")
for r in py_chunks:
    print(f"  {r[0]} ({r[1]} chunks, lines {r[2]}-{r[3]})")

print("\n" + "=" * 60)
print("ISSUES IN REPOSITORY 7 (FASTAPI)")
print("=" * 60)
cur.execute("""
    SELECT id, issue_number, title, state, labels
    FROM issues
    WHERE repository_id = 7
    LIMIT 10
""")
for r in cur.fetchall():
    print(f"Issue #{r[1]} (DB ID {r[0]}, State: {r[3]}): {r[2]}")

print("\n" + "=" * 60)
print("ISSUES IN REPOSITORY 1 (GH-AW-MCPG)")
print("=" * 60)
cur.execute("""
    SELECT id, issue_number, title, state, labels
    FROM issues
    WHERE repository_id = 1
    LIMIT 10
""")
for r in cur.fetchall():
    print(f"Issue #{r[1]} (DB ID {r[0]}, State: {r[3]}): {r[2]}")

print("\n" + "=" * 60)
print("DISTINCT CODE FILES IN REPO 7 (source_type = 'code')")
print("=" * 60)
conn = sqlite3.connect("repomind.db")
cur = conn.cursor()
cur.execute("SELECT distinct file_path, language, count(*) FROM code_chunks WHERE repository_id=7 AND source_type='code' GROUP BY file_path")
for r in cur.fetchall():
    print(f"  {r[0]} ({r[1]}, {r[2]} chunks)")

print("\n" + "=" * 60)
print("DISTINCT CODE FILES IN REPO 1 (source_type = 'code')")
print("=" * 60)
cur.execute("SELECT distinct file_path, language, count(*) FROM code_chunks WHERE repository_id=1 AND source_type='code' GROUP BY file_path LIMIT 25")
for r in cur.fetchall():
    print(f"  {r[0]} ({r[1]}, {r[2]} chunks)")

conn.close()
