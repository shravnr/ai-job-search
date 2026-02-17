import config
from src.data_loader import JobsDataLoader
from src.search_engine import JobSearchEngine


def get_field_from_v7(job, *keys, default='Unknown'):
    data = job.get('v7_data', {})
    for key in keys:
        if isinstance(data, dict):
            data = data.get(key, {})
        else:
            return default
    return data if data else default


def print_results(results, max_display=10):
    if not results:
        print("\nNo results found.\n")
        return

    for i, job in enumerate(results[:max_display], 1):
        title = get_field_from_v7(job, 'job_titles', 'explicit', 'value') or 'Unknown Position'
        company = get_field_from_v7(job, 'company_profile', 'name') or 'Unknown Company'

        company_profile = get_field_from_v7(job, 'company_profile', default={})
        description = company_profile.get('tagline', 'Not available') if isinstance(company_profile, dict) else 'Not available'

        workplace_type = get_field_from_v7(job, 'work_arrangement', 'workplace_type') or 'Not specified'

        locations = get_field_from_v7(job, 'work_arrangement', 'workplace_locations', default=[])
        location_str = ''
        if isinstance(locations, list) and locations:
            city = locations[0].get('city', '')
            state = locations[0].get('state', '')
            if city and state:
                location_str = f" • {city}, {state}"
            elif state:
                location_str = f" • {state}"
            elif city:
                location_str = f" • {city}"
            if len(locations) > 1:
                location_str += f" (+{len(locations)-1} more)"

        seniority = get_field_from_v7(job, 'experience_requirements', 'seniority_level') or 'Not specified'

        comp_benefits = get_field_from_v7(job, 'compensation_and_benefits', default={})
        salary_str = 'Not provided'
        if isinstance(comp_benefits, dict):
            salary_data = comp_benefits.get('salary', {})
            if isinstance(salary_data, dict):
                low = salary_data.get('low')
                high = salary_data.get('high')
                if low and high:
                    salary_str = f"${low:,.0f} - ${high:,.0f}"
                elif low:
                    salary_str = f"${low:,.0f}+"
                elif high:
                    salary_str = f"Up to ${high:,.0f}"

        visa_status = 'Unknown'
        if isinstance(comp_benefits, dict):
            benefits = comp_benefits.get('benefits', {})
            if isinstance(benefits, dict):
                visa = benefits.get('visa_sponsorship')
                if visa is True:
                    visa_status = 'Available'
                elif visa is False:
                    visa_status = 'Not available'

        apply_url = job.get('apply_url', 'Not provided')

        print(f"{'=' * 70}")
        print(f"#{i}")
        print(f"Role: {title}")
        print(f"Company: {company}")
        print(f"Description: {description}")
        print(f"Work Type: {workplace_type}{location_str}")
        print(f"Experience: {seniority}")
        print(f"Salary: {salary_str}")
        print(f"Visa Sponsorship: {visa_status}")
        print(f"Apply: {apply_url}")
    print()


def run_flow(engine, flow_label, steps, max_display=10):
    """Run a search + refinement flow."""
    print(f"\n{'#' * 70}")
    print(f"  {flow_label}")
    print(f"{'#' * 70}")

    engine.reset_conversation()
    first = True

    for step in steps:
        if first:
            print(f"\nSearch: {step}")
            print('=' * 70)
            results = engine.search(step)
            first = False
        else:
            print(f"\nRefine: {step}")
            print('=' * 70)
            results = engine.refine(step)

        print_results(results, max_display=max_display)


def main():
    print("\n" + "=" * 70)
    print("  AI JOB SEARCH ENGINE")
    print("  Hiring Cafe Take-Home Assignment")
    print("=" * 70)

    print(f"\nLoading {config.MAX_JOBS_DEV:,} jobs from dataset...")
    loader = JobsDataLoader(config.JOBS_FILE)
    jobs = loader.load_jobs(max_jobs=config.MAX_JOBS_DEV)
    engine = JobSearchEngine(jobs)
    print(f"Ready. Running demo with 6 search flows...\n")

    MAX_DISPLAY = 10

    run_flow(engine, "FLOW 1: Data Engineer → Remote → Senior", [
        "data engineer jobs",
        "make it remote",
        "just show senior positions",
    ], MAX_DISPLAY)

    run_flow(engine, "FLOW 2: Software Engineer → East Coast → New York", [
        "software engineer positions",
        "on the east coast",
        "specifically in New York",
    ], MAX_DISPLAY)

    run_flow(engine, "FLOW 3: Machine Learning → Senior → 100k+ Salary", [
        "machine learning roles",
        "senior level only",
        "with 100k+ salary",
    ], MAX_DISPLAY)

    run_flow(engine, "FLOW 4: Software Engineer → Visa Sponsorship → Remote", [
        "software engineer roles",
        "with visa sponsorship",
        "remote",
    ], MAX_DISPLAY)

    run_flow(engine, "FLOW 5: Product Manager → Senior → Above 100k", [
        "product manager roles",
        "senior level",
        "above 100k salary",
    ], MAX_DISPLAY)

    run_flow(engine, "FLOW 6: Data Science → Social Good → Remote", [
            "data science jobs",
            "at companies that care about social good",
            "make it remote",
        ], MAX_DISPLAY)

    # ── Session Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  SESSION SUMMARY")
    print("=" * 70)
    total_tokens = engine.get_total_tokens_used()
    total_cost = engine.get_estimated_cost()
    print(f"  Total flows:   6")
    print(f"  Total queries: 18")
    print(f"  Tokens used:   {total_tokens:,}")
    print(f"  Total cost:    ${total_cost:.6f}")
    print(f"  Budget used:   {(total_cost / 10) * 100:.1f}% of $10.00")
    print("=" * 70)
    print("\nDemo complete.\n")


if __name__ == "__main__":
    main()