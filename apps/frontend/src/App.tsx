import { useEffect, useState } from "react";
import JobList from "./pages/JobList";
import JobPage from "./pages/JobPage";
import NewJob from "./pages/NewJob";

export default function App() {
  const [hash, setHash] = useState(window.location.hash || "#/");
  useEffect(() => {
    const on = () => setHash(window.location.hash || "#/");
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  const job = /^#\/jobs\/([^/]+)$/.exec(hash);
  let page;
  if (job) page = <JobPage key={job[1]} id={decodeURIComponent(job[1])} />;
  else if (hash === "#/new") page = <NewJob />;
  else page = <JobList />;

  return (
    <>
      <header>
        <a href="#/" className="brand">VoxShift</a>
        <nav>
          <a href="#/">Jobs</a>
          <a href="#/new">New job</a>
        </nav>
      </header>
      <main>{page}</main>
    </>
  );
}
