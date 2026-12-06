/** Loading and error states shared by the pages. */
export function Loading() {
  return <p className="muted pad">Loading the latest numbers…</p>;
}

export function Failed({ error }: { error: string }) {
  return (
    <div className="card pad">
      <h2>No data yet</h2>
      <p className="muted">
        The daily forecast job has not published this file yet, or it could not be reached ({error}).
      </p>
    </div>
  );
}
