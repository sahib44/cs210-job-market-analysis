-- name: top_skills_overall
SELECT s.skill_name, COUNT(*) AS n_postings
FROM posting_skills ps JOIN skills s USING (skill_id)
GROUP BY s.skill_name ORDER BY n_postings DESC LIMIT 25;

-- name: top_skills_by_state
SELECT * FROM (
  SELECT l.state, s.skill_name, COUNT(*) AS n,
         RANK() OVER (PARTITION BY l.state ORDER BY COUNT(*) DESC) AS rk
  FROM postings p
  JOIN locations l USING (location_id)
  JOIN posting_skills ps USING (job_id)
  JOIN skills s USING (skill_id)
  WHERE l.state IS NOT NULL
  GROUP BY l.state, s.skill_name
) WHERE rk <= 5 ORDER BY state, rk;

-- name: top_skills_by_industry
SELECT * FROM (
  SELECT i.industry_name, s.skill_name, COUNT(*) AS n,
         RANK() OVER (PARTITION BY i.industry_name ORDER BY COUNT(*) DESC) AS rk
  FROM posting_industries pi
  JOIN industries i USING (industry_id)
  JOIN posting_skills ps USING (job_id)
  JOIN skills s USING (skill_id)
  GROUP BY i.industry_name, s.skill_name
) WHERE rk <= 5 ORDER BY industry_name, rk;

-- name: top_skills_by_cluster
SELECT * FROM (
  SELECT ca.cluster_id, s.skill_name, COUNT(*) AS n,
         RANK() OVER (PARTITION BY ca.cluster_id ORDER BY COUNT(*) DESC) AS rk
  FROM cluster_assignments ca
  JOIN posting_skills ps USING (job_id)
  JOIN skills s USING (skill_id)
  GROUP BY ca.cluster_id, s.skill_name
) WHERE rk <= 5 ORDER BY cluster_id, rk;

-- name: company_salary_rank
SELECT c.name, COUNT(*) AS n, ROUND(AVG(sal.annual_mid)) AS avg_salary,
       RANK() OVER (ORDER BY AVG(sal.annual_mid) DESC) AS salary_rank
FROM postings p
JOIN companies c USING (company_id)
JOIN salaries sal USING (job_id)
GROUP BY c.name HAVING COUNT(*) >= 5
ORDER BY salary_rank LIMIT 25;

-- name: skill_salary_premium
WITH overall AS (SELECT AVG(annual_mid) AS m FROM salaries)
SELECT s.skill_name, COUNT(*) AS n,
       ROUND(AVG(sal.annual_mid)) AS avg_salary,
       ROUND(AVG(sal.annual_mid) - (SELECT m FROM overall)) AS premium_vs_overall
FROM posting_skills ps
JOIN skills s USING (skill_id)
JOIN salaries sal USING (job_id)
GROUP BY s.skill_name HAVING COUNT(*) >= 30
ORDER BY premium_vs_overall DESC;

-- name: salary_disclosure_by_state
SELECT l.state, COUNT(*) AS n,
       ROUND(AVG(sal.job_id IS NOT NULL), 3) AS disclosure_rate
FROM postings p
JOIN locations l USING (location_id)
LEFT JOIN salaries sal USING (job_id)
WHERE l.state IS NOT NULL
GROUP BY l.state HAVING COUNT(*) >= 50
ORDER BY disclosure_rate DESC;

-- name: monthly_postings_growth
WITH m AS (
  SELECT substr(listed_date, 1, 7) AS month, COUNT(*) AS n
  FROM postings WHERE listed_date IS NOT NULL GROUP BY month
)
SELECT month, n, LAG(n) OVER (ORDER BY month) AS prev_n,
       ROUND(1.0 * (n - LAG(n) OVER (ORDER BY month)) / LAG(n) OVER (ORDER BY month), 3) AS growth
FROM m ORDER BY month;
