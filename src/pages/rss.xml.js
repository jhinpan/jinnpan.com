import rss from "@astrojs/rss";
import { SITE } from "@consts";
import { LATEST } from "@data/home";
import { PROJECTS_DATA } from "@data/projects";

export function GET(context) {
  const libraryItems = LATEST.map((item) => ({
    title: item.title.en,
    description: item.description ?? `${item.label} · ${item.title.en}`,
    pubDate: new Date(item.date),
    link: item.href,
  }));

  const projectItems = PROJECTS_DATA.map((project) => ({
    title: project.title,
    description: project.description,
    pubDate: new Date(project.date),
    link: `/en/projects/${project.id}/`,
  }));

  const items = [...libraryItems, ...projectItems].sort(
    (a, b) => b.pubDate.valueOf() - a.pubDate.valueOf(),
  );

  return rss({
    title: SITE.TITLE,
    description: SITE.DESCRIPTION,
    site: context.site,
    items,
  });
}
