-- Every mapped posting is counted once per industry, including those with no detected skills.
WITH membership AS (
  SELECT DISTINCT i.industry_name, pi.job_id
  FROM industries i JOIN posting_industries pi USING (industry_id)
), totals AS (
  SELECT industry_name, COUNT(*) AS n_postings FROM membership GROUP BY industry_name
)
SELECT m.industry_name, s.skill_name, COUNT(*) AS n_mentions, t.n_postings,
       CAST(COUNT(*) AS REAL) / t.n_postings AS mention_share
FROM membership m JOIN totals t USING (industry_name)
JOIN posting_skills ps USING (job_id) JOIN skills s USING (skill_id)
WHERE t.n_postings >= 100
GROUP BY m.industry_name, s.skill_name
ORDER BY m.industry_name, n_mentions DESC, s.skill_name;
